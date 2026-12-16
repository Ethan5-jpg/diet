"""Flexible partial linear associations. Estimate nuisance functions out of family."""
import time
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer, StandardScaler

from inventory import FAM, STUDY, check, sha, write
from layers import BEHAV, EXTRA, MED, joined
from paths import adjusted, clipped, many, path, zscore
from prediction import DEVICE, ORDERS
from scores import confounders

TARGETS = ("fatmass", "vat", "bmi", "sos", "meanCGM", "dayCV", "mag", "tag492", "sleepHR")
MODES = ("main", "expanded", "body")


def fold_ids(g, seed):
    group_count = int(g.max()+1)
    return (np.random.default_rng(seed).permutation(group_count) % 5)[g]


def residuals(c, v, g, seed):
    """Preserve marginal z units for all three response columns."""
    folds = fold_ids(g, seed)
    smooth = np.empty_like(v)
    trees = np.empty_like(v)
    for j in range(5):
        te = folds == j
        tr = ~te
        check(not set(g[te]) & set(g[tr]), "nonlinear leakage")
        # Ignore absent or constant columns within this training fold.
        cols = np.ptp(c[tr], axis=0) > 1.e-9
        z = c[:, cols]
        continuous = np.asarray([len(np.unique(col)) >= 15 for col in z[tr].T])
        spline = SplineTransformer(n_knots=4, degree=3, include_bias=False, extrapolation="linear")
        spline.fit(z[tr][:, continuous])
        w = np.column_stack([z, spline.transform(z[:, continuous])])
        scale = StandardScaler().fit(w[tr])
        smooth[te] = Ridge(alpha=10.).fit(scale.transform(w[tr]), v[tr]).predict(scale.transform(w[te]))
        for k in range(v.shape[1]):
            fit = HistGradientBoostingRegressor(max_iter=70, max_leaf_nodes=7, l2_regularization=5.,
                learning_rate=.06, min_samples_leaf=20, early_stopping=False, random_state=seed+j)
            trees[te, k] = fit.fit(z[tr], v[tr, k]).predict(z[te])
    return {"spline": v-smooth, "boost": v-trees, "blend": v-.5*(smooth+trees)}


def fit(t, y, x, m, mode, seed):
    adj, raw = [], []
    if mode != "main":
        adj = ["events", "carb", "protein", "sodium", "upf" if x == "fiber" else "fiber"]
        raw = BEHAV + MED
    if mode == "body":
        adj.append("bmi")
    device = y in DEVICE
    d = t.dropna(subset=[y, x, m, *adj, *raw] + (["device"] if device else []))
    c = confounders(d, np.ones(len(d), dtype=bool), device)
    if adj:
        c = np.column_stack([c, clipped(d[adj].to_numpy(float)), d[raw].to_numpy(float)])
    v = zscore(clipped(d[[x, m, y]].to_numpy(float)))
    g = pd.factorize(d[FAM])[0]
    check(g.max() >= 99, "test families")
    r = {"linear": path(d, x, m, y, extra=adj, device=device,
                        c_more=d[raw].to_numpy(float) if raw else None)}
    for key, a in residuals(c, v, g, seed).items():
        u = many(np.ones((len(a), 1))/np.sqrt(len(a)), *a.T, g)
        z = {k: float(np.asarray(v).ravel()[0]) for k, v in u.items()}
        z.update(n=len(d), families=int(g.max()+1), seed=seed,
                 approx_ci_ab=[z["ab"]-1.96*z["sab"], z["ab"]+1.96*z["sab"]])
        r[key] = z
    return r


def main():
    start = time.monotonic()
    dest = EXTRA/"flexible.json"
    check(not dest.exists(), "previous nonlinear analysis")
    data = joined()
    out = {}
    for i, role in enumerate(["reserved", "outside"]):
        t = data.loc[data.role.eq(role)]
        by_mode = out[role] = {}
        for mode in MODES:
            tests = by_mode[mode] = {}
            for y, x, m in ORDERS:
                if y not in TARGETS or (y == "bmi" and mode == "body"):
                    continue
                r = tests[y] = fit(t, y, x, m, mode, 20266210+i)
            for k in ["linear", "spline", "boost", "blend"]:
                q = adjusted([r[k]["joint"] for r in tests.values()], size=len(TARGETS))
                for r, a in zip(tests.values(), q, strict=True):
                    r[k]["holm"] = float(a)
            for y, r in tests.items():
                print("%-9s %-8s %-10s %4d OLS%+.4f spline%+.4f boost%+.4f combo%+.4f Holm%.3g" % (
                    role, mode, y, r["linear"]["n"], r["linear"]["ab"], r["spline"]["ab"],
                    r["boost"]["ab"], r["blend"]["ab"], r["blend"]["holm"]), flush=True)
    write(dest, dict(results=out, seconds=time.monotonic()-start, code=sha(STUDY/"flexible.py")))
    print("FLEXIBLE COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
