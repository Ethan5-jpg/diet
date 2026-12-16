"""Calibrate paired DXA and CGM participants to three observed reference samples."""
import json
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.special import logsumexp

from inventory import FAM, STUDY, WORK, check, sha, write
from layers import EXTRA, joined
from paths import clipped, design, gram_fit, orthogonal, zscore
from scores import confounders

ROLES = ("reserved", "outside")
TARGETS = ("eligible", "glucose", "fat")
Y = ["fatmass", "meanCGM"]
X, M = "fiber", "gut_fiber"


def basis(t, target):
    cols = [X, M]+{"eligible": [], "glucose": ["meanCGM"], "fat": ["fatmass"]}[target]
    b = zscore(clipped(t[cols].to_numpy(float)))
    ii, jj = np.triu_indices(len(cols))
    terms = confounders(t, np.ones(len(t), bool), target == "glucose")
    extra = clipped(t[["days", "kcal"]].to_numpy(float))
    years = pd.get_dummies(t["first"].dt.year).to_numpy(float)
    a = np.column_stack([terms, years, extra, b, b[:, ii]*b[:, jj]])
    sd = a.std(0)
    use = sd >= .05
    z = (a[:, use]-a[:, use].mean(0))/sd[use]
    check(np.isfinite(z).all(), "calibration terms")
    return z


def calibrate(z, mult, ridge=.05, init=None):
    """Regularized exponential tilting. Normalize paired weights to sum to one."""
    check(np.min(mult) >= 0 and np.sum(mult) > 0 and ridge > 0, "calibration inputs")
    k = z.shape[1]
    theta = np.zeros(k) if init is None else init.copy()
    counts = np.full(len(z), -np.inf)
    counts[mult > 0] = np.log(mult[mult > 0])
    for _ in range(60):
        h = counts+z@theta
        base = logsumexp(h)
        v = np.exp(h-base)
        mu = v@z
        grad = mu+ridge*theta
        if np.max(np.abs(grad)) < 1.e-7:
            return v, theta
        hess = z.T@(v[:, None]*z)-np.outer(mu, mu)+ridge*np.eye(k)
        delta = solve(hess, grad, assume_a="pos")
        direction = z@delta
        step = 1.
        for j in range(30):
            u = theta-step*delta
            if (logsumexp(h-step*direction)-base + .5*ridge*((u@u)-(theta@theta))
                    <= -1.e-4*step*(grad@delta)+1.e-14):
                theta = u
                break
            step *= .5
        else:
            raise ValueError("calibration line search")
    raise ValueError("calibration iteration limit")


def solve_pair(q, v):
    z = np.column_stack([np.ones(len(q)), orthogonal(q-q.mean(0))*np.sqrt(len(q)), v])
    p = q.shape[1]
    check(z.shape[1] == p+4, "paired columns")

    def fit(weight):
        w = len(v)*weight/weight.sum()
        gram = z.T@(w[:, None]*z)
        return gram_fit(gram[None], p)["ab"][0]
    return fit


def estimate(d, target, draws, seed):
    t = d.dropna(subset=[X, M])
    if target == "glucose":
        t = t.dropna(subset=["meanCGM", "device"])
    elif target == "fat":
        t = t.dropna(subset=["fatmass"])
    u, q, v, _, _ = design(t, X, M, Y, device=True)
    paired = t.index.isin(u.index)
    check(t.index.is_unique and u.index.equals(t.index[paired]) and u[FAM].nunique() >= 100, "paired")
    g = pd.factorize(t[FAM])[0]
    n = int(g.max()+1)
    z = basis(t, target)
    a, b = z[paired], np.ones(len(u))
    fit = solve_pair(q, v)
    rows, init = {}, None
    for r in [0., .05, .01, .2]:
        if r > 0:
            w, h = calibrate(a, b, r)
            if r == .05:
                init = h
        else:
            w = b/len(b)
        estimates = fit(w)
        rows[str(r)] = dict(estimate=estimates.tolist(), gap=float(abs(estimates[0])-abs(estimates[1])),
                            max_weight=float(w.max()*len(w)), effective=float(1./(w@w)),
                            balance=float(np.max(np.abs(w@a))))
    rng = np.random.default_rng(seed)
    arr = np.empty((draws, 2))
    for j in range(draws):
        m = np.bincount(rng.integers(0, n, size=n), minlength=n)[g].astype(float)
        centre = (m@z)/m.sum()
        w, _ = calibrate(a-centre, m[paired], init=init)
        arr[j] = fit(w)
    check(np.isfinite(arr).all(), "paired resamples")
    stats = {}
    for name, y, count in [
            ("fat", arr[:, 0], 1), ("mean", arr[:, 1], 1),
            ("gap", np.abs(arr[:, 0])-np.abs(arr[:, 1]), 3),
            ("minus", arr[:, 0]-arr[:, 1], 6), ("plus", arr[:, 0]+arr[:, 1], 6)]:
        stats[name] = np.quantile(y, [.025/count, 1.-.025/count]).tolist()
    return dict(target=len(t), paired=len(u), families=int(u[FAM].nunique()), rows=rows, seed=seed,
                draws=draws, intervals=stats, larger=max(stats["minus"][1], stats["plus"][1]) < 0
                or min(stats["minus"][0], stats["plus"][0]) > 0)


def main():
    start = time.monotonic()
    dest = EXTRA/"coverage.json"
    check(not dest.exists(), "existing paired calibration")
    data = joined()
    results = {}
    for j, role in enumerate(ROLES):
        d = data.loc[data.role.eq(role)]
        old = json.loads((WORK/role/"fixed.json").read_bytes())["pairs"]["fatmass"]
        out = results[role] = {}
        for i, target in enumerate(TARGETS):
            z = out[target] = estimate(d, target, 2499, 722001+20*j+i)
            rows = z["rows"]
            check(z["paired"] == old["n"] and np.allclose(rows["0.0"]["estimate"],
                  [old["target"], old["anchor"]], rtol=0., atol=1.e-9), "unweighted replay")
            print(role, target, z["target"], z["paired"], "supported", z["larger"])
            for k in ["0.0", "0.05", "0.01", "0.2"]:
                a = rows[k]
                print(k, "max SMD %.4f ESS %.1f maxW %.2f ab %+.5f %+.5f gap %.5f" %
                      (a["balance"], a["effective"], a["max_weight"], *a["estimate"], a["gap"]))
            print("sim", np.round([z["intervals"][k] for k in ("gap", "minus", "plus")], 5).ravel(), flush=True)
    write(dest, dict(results=results, code=sha(STUDY/"pair_coverage.py"), elapsed=time.monotonic()-start))
    print("COVERAGE COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
