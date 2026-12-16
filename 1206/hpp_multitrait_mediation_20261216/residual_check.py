"""Residual correlation sensitivity for two paired standardized projections."""
import json
import time

import numpy as np

from inventory import STUDY, WORK, check, sha, write
from layers import EXTRA, joined
from paths import design, grouped, orthogonal

GRID = [.05, .10, .20]
SIZE = ["bmi", "waist", "height"]


def bound(prod, coef, d):
    f = d/np.sqrt(1-d*d)
    return np.maximum(0., np.abs(prod[:, 0])-coef[:, 0]*f)-np.abs(prod[:, 1])-coef[:, 1]*f


def sensitivity(gram, k):
    """Last columns are X, M, Y1, Y2. Gram rows represent a family resample."""
    cc = gram[:, :k, :k]
    cv, vv = gram[:, :k, k:], gram[:, k:, k:]
    sd = np.sqrt(np.diagonal(vv, axis1=1, axis2=2)-cv[:, 0]**2/cc[:, 0, 0, None])
    z = vv - cv.transpose(0, 2, 1) @ np.linalg.pinv(cc, hermitian=True, rcond=1.e-10) @ cv
    z = z/sd[:, :, None]/sd[:, None, :]
    a = z[:, 0, 1:2]/z[:, 0, 0:1]
    h = z[:, 1:, 1:]-z[:, 1:, 0:1]@z[:, 0:1, 1:]/z[:, 0:1, 0:1]
    m, my = h[:, 0, 0:1], h[:, 0, 1:]
    y = np.diagonal(h[:, 1:, 1:], axis1=1, axis2=2)
    b = my/m
    s = np.sqrt((y-b*my)/m)
    rho = my/np.sqrt(m*y)
    check(np.allclose(b, s*rho/np.sqrt(1-rho**2), atol=1.e-8), "partial correlation")
    ab, scale = a*b, abs(a)*s
    observed = bound(ab, scale, 0.)
    margin = np.maximum(observed, 0.)
    critical = margin/np.hypot(scale.sum(1), margin)
    check(np.allclose(bound(ab, scale, critical), np.minimum(observed, 0.), atol=1.e-8), "gap boundary")
    return np.column_stack([ab, rho, scale, observed, critical, *[bound(ab, scale, d) for d in GRID]])


def diagnostic(t, extra, seed, draws):
    u, q, v, g, _ = design(t, "fiber", "gut_fiber", ["fatmass", "meanCGM"], device=True, extra=extra)
    n, k = q.shape
    x = np.column_stack([np.ones(n), orthogonal(q-q.mean(0))*np.sqrt(n), v])
    check(x.shape[1] == k+4, "basis")
    a, b = np.triu_indices(k+4)
    f = int(g.max()+1)
    check(f >= 100, "pair support")
    block = grouped(x[:, a]*x[:, b], g, f)
    rng = np.random.default_rng(seed)
    out = []
    for j in range(0, draws, 128):
        w = rng.multinomial(f, np.full(f, 1./f), size=min(128, draws-j))
        if not j:
            w = np.vstack([np.ones(f), w])
        gram = np.zeros((len(w), k+4, k+4))
        gram[:, a, b] = gram[:, b, a] = w@block
        out.append(sensitivity(gram, k))
    estimates = np.concatenate(out)
    names = ["fat", "meanCGM", "zero_fat", "zero_glucose", "scale_fat", "scale_glucose",
             "gap", "critical"]+["worst_"+str(g) for g in GRID]
    check(estimates.shape == (draws+1, len(names)) and np.isfinite(estimates).all(), "finite diagnostics")
    z = {name: dict(value=float(row[0]), range=np.quantile(row[1:], [.025, .975]).tolist())
         for name, row in zip(names, estimates.T, strict=True)}
    return dict(n=len(u), families=f, seed=seed, draws=draws, estimates=z)


def main():
    start = time.monotonic()
    dest = EXTRA/"residual_check.json"
    check(not dest.exists(), "existing residual diagnostic")
    data = joined()
    results = {}
    for j, role in enumerate(["reserved", "outside"]):
        d = data.loc[data.role.eq(role)]
        t = d.dropna(subset=SIZE)
        old = json.loads((WORK/role/"fixed.json").read_bytes())["pairs"]["fatmass"]
        rows = results[role] = {}
        for mode, frame, more in [("original", d, []), ("same", t, []), ("size", t, SIZE)]:
            r = rows[mode] = diagnostic(frame, more, 120210+j, 4999)
            e = r["estimates"]
            if mode == "original":
                check(r["n"] == old["n"] and np.allclose([e["fat"]["value"], e["meanCGM"]["value"]],
                      [old["target"], old["anchor"]], atol=1.e-8), "paired replay")
            print(role, mode, r["n"], "pF pG rhoF rhoG kF kG gap critical worst5/10/20")
            print(np.round([s["value"] for s in e.values()], 5))
            print("critical range", np.round(e["critical"]["range"], 5), "rhoF", np.round(e["zero_fat"]["range"], 5))
        check(rows["same"]["n"] == rows["size"]["n"], "same anthropometry rows")
    write(dest, dict(results=results, code=sha(STUDY/"residual_check.py"), elapsed=time.monotonic()-start))
    print("RESIDUAL CHECK COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
