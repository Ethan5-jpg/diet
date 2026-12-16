"""Value of a full gut profile after ordinary anthropometric measurements."""
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve

from interactions import PANELS, ROLES, errors, linear, scale
from inventory import FAM, STUDY, check, sha, write
from layers import EXTRA, joined
from paths import clipped
from prediction import DEVICE
from scores import clr, confounders
from transfer import abundance

ENDPOINTS = [(y, x) for y, x in PANELS if y not in ["bmi", "waist"]]
ADJUST = ["bmi", "waist", "height"]
NAMES = ["gut", "body", "after_body"]


def backgrounds(t, ab, response, train, device):
    h = confounders(t, train, device)
    body = scale(clipped(t[ADJUST].to_numpy(float), train), train)
    sex = t.sex_code.to_numpy(float)
    extra = np.column_stack([h, body, body**2, body*sex[:, None]])
    sel = np.flatnonzero((ab[train] > 0).mean(0) >= .10)
    check(len(sel) > 5, "microbiome features")
    z = scale(clr(ab, sel), train)
    out = []
    for c in [h, extra]:
        u = z-linear(c, z, train)
        v = linear(c, response, train)
        g = u[train].T@u[train]
        g.flat[::len(g)+1] += train.sum()
        w = solve(g, u[train].T@(response-v)[train], assume_a="pos")
        out.extend([v, v+u@w])
    return np.stack(out, axis=2)


def clinical_models(t, ab, x, y):
    train = t.role.eq("discovery").to_numpy()
    folds = t.cv_fold.fillna(-1).to_numpy(int)
    check(set(folds[train]) == set(range(5)) and np.all(folds[~train] == -1), "family folds")
    check(t.assign(block=folds).groupby(FAM).block.nunique().max() == 1, "family overlap")
    a = scale(clipped(t[[y, x]].to_numpy(float), train), train)
    response = np.column_stack([a, scale(a[:, 1]**2, train)])
    response[~train, 0] = np.nan
    p = np.full((len(a), 3, 4), np.nan)
    for j in range(-1, 5):
        test = folds == j
        p[test] = backgrounds(t, ab, response, train & ~test, y in DEVICE)[test]
    check(np.isfinite(p).all(), "missing background prediction")
    pred = np.empty((len(a), 4))
    for k in range(4):
        r = response - p[:, :, k]
        pred[:, k] = p[:, 0, k]+linear(r[:, 1:], r[:, 0], train)
    return t.loc[~train], a[~train, 0], pred[~train], int(train.sum())


def compare(a):
    var = a[..., 2]-a[..., 1]**2/a[..., 0]
    check(np.min(var) > 1.e-9, "test variance")
    r = 100.*(1.-a[..., 3:]/var[..., None])
    return r, r[..., [1, 2, 3]]-r[..., [0, 0, 2]]


def summarize(rows, blocks, draws, seed):
    z = np.stack(blocks, axis=1)
    g = len(z)
    r, diff = compare(z.sum(0))
    rng = np.random.default_rng(seed)
    b = []
    for j in range(0, draws, 128):
        w = rng.multinomial(g, np.ones(g)/g, size=min(128, draws-j))
        s = (w@z.reshape(g, -1)).reshape(-1, *z.shape[1:])
        b.append(compare(s)[1])
    bootstrap = np.concatenate(b)
    se = bootstrap.std(0, ddof=1)
    crit = np.quantile(np.max(np.abs(bootstrap-diff)/np.maximum(se, 1.e-10), axis=(1, 2)), .95)
    lo, hi = diff-crit*se, diff+crit*se
    for i, (key, record) in enumerate(rows.items()):
        record.update(critical=float(crit), r2=r[i].tolist(), tests=int(diff.size))
        for j, k in enumerate(NAMES):
            record[k] = dict(gain=float(diff[i, j]), ci=np.quantile(bootstrap[:, i, j], [.025, .975]).tolist(),
                             simultaneous=[float(lo[i, j]), float(hi[i, j])])
        print("%-17s %4d host %+.2f microbiome gain %+.3f body gain %+.3f after body %+.3f [%+.3f,%+.3f]" % (
            key, record["n"], r[i, 0], *diff[i], lo[i, 2], hi[i, 2]), flush=True)


def main():
    start = time.monotonic()
    dest = EXTRA/"clinical.json"
    check(not dest.exists(), "clinical comparison already present")
    data = joined().dropna(subset=[*ADJUST, "gut_fiber", "gut_upf", "panel3", "gut_shannon"])
    data["ratio"] = np.log(data.fatmass.where(data.fatmass > 0)/data.lean.where(data.lean > 0))
    ab, _ = abundance(data)
    rows = {role: {} for role in ROLES}
    blocks = {role: [] for role in ROLES}
    groups = {role: pd.Index(data.loc[data.role.eq(role), FAM].unique()) for role in ROLES}
    for y, x in ENDPOINTS:
        needs = [x, y]+(["device"] if y in DEVICE else [])
        ok = data[needs].notna().all(1).to_numpy()
        t, v, pred, n = clinical_models(data.loc[ok], ab[ok], x, y)
        for role in ROLES:
            subset = t.role.eq(role).to_numpy()
            g = groups[role].get_indexer(t.loc[subset, FAM])
            check(g.min() >= 0 and len(np.unique(g)) >= 100, "test support")
            rows[role][x+"_"+y] = dict(n=int(subset.sum()), families=int(len(np.unique(g))), n_train=n)
            blocks[role].append(errors(v[subset], pred[subset], g, len(groups[role])))
        print("ready", x, y, flush=True)
    draws = 9999
    for j, role in enumerate(ROLES):
        print(role)
        summarize(rows[role], blocks[role], draws, 113623+j)
    write(dest, dict(results=rows, draws=draws, elapsed=time.monotonic()-start, code=sha(STUDY/"clinical.py")))
    print("CLINICAL COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
