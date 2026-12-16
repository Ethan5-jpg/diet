"""Test-set R-squared change from adding a score, then adding its dietary interaction."""
import time

import numpy as np
import pandas as pd

from inventory import FAM, STUDY, check, sha, write
from layers import CAND, EXTRA, joined
from paths import clipped, grouped
from phenotypes import CGM, PANEL
from scores import confounders

ORDERS = [(y, "fiber", "gut_fiber") for y in PANEL] + [
    (y, "upf", "gut_upf") if y in ("tag492", "mag", "sleepHR", "mfdfa") else
    (y, "fiber", "oral_fiber" if y == "lyingDBP" else "gut_fiber") for y in CAND
]
DEVICE = CGM | {"mag"}


def predictions(d, y, x, m, role, extra=()):
    """Train on family-OOF scores in discovery; apply coefficients unchanged to the test role."""
    cols = [x, m, y, *extra]
    use = d.role.isin(["discovery", role])
    if y in DEVICE:
        use &= d.device.notna()
    t = d.loc[use].dropna(subset=cols)
    train = t.role.eq("discovery").to_numpy()
    fam = t[FAM]
    g = pd.factorize(fam[~train])[0]
    if len(np.unique(g)) < 100:
        return None
    check(not set(fam[train]) & set(fam[~train]), "test families in training")
    c = confounders(t, train, device=y in DEVICE)
    v = clipped(t[cols].to_numpy(float), train)
    means, scale = v[train].mean(axis=0), v[train].std(axis=0)
    check(scale.min() > 1.e-10, "training variance")
    v = (v-means)/scale
    a, b, target = v[:, :3].T
    model = np.column_stack([c, v[:, 3:], a, b, a*b])
    preds = []
    for k in range(3):
        z = model[:, :model.shape[1] - 2 + k]
        beta = np.linalg.lstsq(z[train], target[train], rcond=1.e-10)[0]
        preds.append(z[~train] @ beta)
    return int(train.sum()), target[~train], np.column_stack(preds), g


def r2_rows(s):
    var = s[:, 2] - s[:, 1]**2/s[:, 0]
    check(var.min() > 1.e-8, "zero test variance")
    return 100.*(1.-s[:, 3:]/var[:, None])


def gains(fit, seed, draws=19999, tests=32):
    if fit is None:
        return dict(status="low support")
    n, y, pred, g = fit
    groups = int(g.max()+1)
    ss = grouped(np.column_stack([np.ones(len(y)), y, y*y, (y[:, None]-pred)**2]), g, groups)
    pt = r2_rows(ss.sum(axis=0)[None, :])[0]
    rng = np.random.default_rng(seed)
    diffs = []
    for j in range(0, draws, 128):
        w = rng.multinomial(groups, np.full(groups, 1./groups), size=min(128, draws-j))
        diffs.append(np.diff(r2_rows(w @ ss), axis=1))
    b = np.vstack(diffs)
    out = dict(n_train=n, n=len(y), families=groups, r2=pt.tolist(), draws=draws, seed=seed, tests=tests)
    for k, z in enumerate(("score", "interaction")):
        out[z] = dict(gain=float(pt[k+1]-pt[k]), ci=np.quantile(b[:, k], [.025, .975]).tolist(),
                      simultaneous=np.quantile(b[:, k], [.025/tests, 1.-.025/tests]).tolist())
    return out


def main():
    start = time.monotonic()
    dest = EXTRA/"prediction.json"
    check(not dest.exists(), "prediction checks done already")
    d = joined()
    rows = {}
    for j, role in enumerate(["reserved", "outside"]):
        rows[role] = {}
        for i, (y, x, m) in enumerate(ORDERS):
            r = gains(predictions(d, y, x, m, role), seed=20262771+100*j+i)
            rows[role][y] = dict(x=x, m=m, **r)
            if "r2" in r:
                print("%-9s %-10s %4d R2 %.2f first %+.3f [%+.3f,%+.3f] interaction %+.3f [%+.3f,%+.3f]" % (
                    role, y, r["n"], r["r2"][0], r["score"]["gain"], *r["score"]["ci"],
                    r["interaction"]["gain"], *r["interaction"]["ci"]), flush=True)
    write(dest, dict(results=rows, elapsed=time.monotonic()-start, code=sha(STUDY/"prediction.py")))
    print("PREDICTION COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
