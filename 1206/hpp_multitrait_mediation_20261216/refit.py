"""Refit both training and test projections under independent family resampling.

The score is high dimensional. Report the bootstrap distribution and its offset
from the full-data point estimate, alongside the original conditional intervals.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve

from inventory import FAM, STUDY, WORK, check, sha, write
from layers import EXTRA, joined
from paths import clipped, orthogonal
from prediction import DEVICE, ORDERS
from scores import EPS, confounders, residual
from transfer import abundance

AXES = ["fiber", "upf"]
ROLES = ["reserved", "outside"]
TARGETS = [*ORDERS[:8]]+[r for r in ORDERS[8:] if r[0] in ("tag492", "sleepHR", "mag")]
NAMES = [z[0] for z in TARGETS]+["paired_fat", "paired_cgm", "gap", "minus", "plus"]
ROOT = EXTRA/"refit"
SEED = 855230


def ridge(x, c, logs, positive):
    """Refit the two dietary targets together in a training resample."""
    i = np.flatnonzero(positive.mean(0) >= .10)
    check(len(i) > 5, "support")
    z = logs[:, i]
    z -= z.mean(1)[:, None]
    s = z.std(0)
    check(s.min() > 1.e-10, "zero training spread")
    xx = clipped(x)
    xx = (xx-xx.mean(0))/xx.std(0)
    z = residual(c, z/s)
    g = z.T@z
    g.flat[::len(g)+1] += len(z)
    coef = solve(g, z.T@residual(c, xx), assume_a="pos")/s[:, None]
    return i, coef-coef.mean(0)


def resample(g, rng):
    f = int(g.max()+1)
    count = np.bincount(rng.integers(0, f, size=f), minlength=f)
    return np.repeat(np.arange(len(g)), count[g])


def population():
    d = joined().dropna(subset=["gut_fiber", "gut_upf", *AXES])
    check(d.groupby(FAM).role.nunique().max() == 1, "cross-role family")
    p, _ = abundance(d)
    train = d.role.eq("discovery").to_numpy()
    t = d.loc[train]
    c = confounders(t, np.ones(len(t), bool))
    g = pd.factorize(t[FAM])[0]
    z = np.log(p+EPS)
    tr = (t[AXES].to_numpy(float), c, z[train], p[train] > 0)
    sel, w = ridge(*tr)
    tests = {}
    for role in ROLES:
        mask = d.role.eq(role).to_numpy()
        test = d.loc[mask]
        data = z[mask].copy()
        m = data[:, sel]@w
        v = test[["gut_fiber", "gut_upf"]].to_numpy()
        check(np.allclose((v-v.mean(0))/v.std(0), (m-m.mean(0))/m.std(0), atol=1.e-8), "held score match")
        tests[role] = (data, prepare(test))
    return tr, g, tests


def prepare(d):
    """Build full-rank covariates once. Their span is unchanged by dropping levels in resamples."""
    g = pd.factorize(d[FAM])[0]
    records = []
    for y, x, _ in [*TARGETS, ("paired_fat", "fiber", "gut_fiber")]:
        paired = y == "paired_fat"
        cols = ["fatmass", "meanCGM"] if paired else [y]
        device = paired or y in DEVICE
        use = d[[x, *cols]+(["device"] if device else [])].notna().all(1).to_numpy()
        t = d.loc[use]
        check(t[FAM].nunique() >= 100, "not enough families")
        c = confounders(t, np.ones(len(t), bool), device)
        q = orthogonal(c)
        matrix = np.column_stack([np.ones(len(t)), orthogonal(q-q.mean(0))*np.sqrt(len(t))])
        check(matrix.shape[1] == q.shape[1], "covariate rank")
        raw = t[[x, *cols]].to_numpy(float)
        slot = np.full(len(d), -1)
        slot[use] = np.arange(use.sum())
        records.append((AXES.index(x), slot, raw, matrix))
    return g, records


def slopes(c, v):
    """M, X, outcome(s), clipped and standardized again on the resampled rows."""
    z = clipped(v)
    z = (z-z.mean(0))/z.std(0)
    inv = np.linalg.pinv(c.T@c, rcond=1.e-10, hermitian=True)
    e = z-c@(inv@(c.T@z))
    m, x, y = e[:, 0], e[:, 1], e[:, 2:]
    a = (x@m)/(x@x)
    r = m-a*x
    return a*(r@y)/(r@r)


def evaluate(inputs, score, rng=None):
    g, records = inputs
    rows = np.arange(len(g)) if rng is None else resample(g, rng)
    out = []
    for j, slot, raw, c in records:
        loc = slot[rows]
        keep = loc >= 0
        i = loc[keep]
        v = np.column_stack([score[rows[keep], j], raw[i]])
        out.extend(slopes(c[i], v).tolist())
    f, a = out[-2:]
    out.extend([abs(f)-abs(a), f-a, f+a])
    return np.asarray(out)


def replay(role, y):
    r = json.loads((WORK/role/"replication.json").read_bytes())
    sel = {k[0]: z for k, z in zip(ORDERS[8:], r["selected"], strict=True)}
    ref = {**r["visit"], **sel}
    v = [ref[k]["ab"] for k, _, _ in TARGETS]
    pair = r["pairs"]["fatmass"]
    f, m = pair["target"], pair["anchor"]
    check(np.allclose(y, [*v, f, m, pair["gap"], f-m, f+m], atol=1.e-8), "held replication")


def fit(tr, g, groups, rep):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, rep]))
    j = np.arange(len(g)) if rep == 0 else resample(g, rng)
    sel, coef = ridge(*(v[j] for v in tr))
    ys = []
    for role in ROLES:
        data, inputs = groups[role]
        z = evaluate(inputs, data[:, sel]@coef, None if rep == 0 else rng)
        if rep == 0:
            replay(role, z)
        ys.append(z)
    return np.stack(ys), len(sel)


def run(draws, step=100):
    start = time.monotonic()
    tr, g, groups = population()
    print("REFIT support", len(g), g.max()+1, flush=True)
    point, k = fit(tr, g, groups, 0)
    print("replayed point", k, point.round(4), flush=True)
    version = sha(STUDY/"refit.py")
    batches, counts = [], []
    for first in range(1, 1+draws, step):
        last = min(first+step, 1+draws)
        tag = "refit_%05d_%05d" % (first, last-1)
        dest = ROOT/(tag+".npz")
        receipt = ROOT/(tag+".json")
        if not receipt.exists():
            y, num = zip(*(fit(tr, g, groups, j) for j in range(first, last)))
            np.savez(dest, y=np.stack(y), num=np.array(num), point=point)
            write(receipt, dict(code=version, digest=sha(dest), seed=SEED, start=first, end=last))
        z = json.loads(receipt.read_bytes())
        check(z["digest"] == sha(dest) and z["code"] == version and z["seed"] == SEED and
              z["start"] == first and z["end"] == last, "altered cache")
        with np.load(dest) as f:
            check(np.allclose(point, f["point"]), "point estimate changed")
            batches.append(f["y"])
            counts.append(f["num"])
        print("completed", last-1, "elapsed", round(time.monotonic()-start, 1), flush=True)
    bt = np.concatenate(batches)
    check(bt.shape == (draws, *point.shape) and np.isfinite(bt).all(), "incomplete family resamples")
    result = {}
    for i, role in enumerate(ROLES):
        target = result[role] = {}
        for j, name in enumerate(NAMES):
            v = bt[:, i, j]
            lo, med, hi = np.quantile(v, [.025, .5, .975])
            target[name] = dict(point=float(point[i, j]), median=float(med), interval=[float(lo), float(hi)],
                                mad=float(np.median(np.abs(v-med))), sd=float(v.std(ddof=1)))
            print("%s %-10s %+.5f median %+.5f [%+.5f,%+.5f]" % (role, name, point[i, j], med, lo, hi))
    return dict(draws=draws, seed=SEED, targets=NAMES, results=result, elapsed=time.monotonic()-start,
                n_terms=np.quantile(np.concatenate(counts), [.025, .5, .975]).tolist(), code=version)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=1999)
    args = ap.parse_args()
    check(args.draws > 1, "too few draws")
    ROOT.mkdir(exist_ok=True)
    dest = ROOT/("summary_%d.json" % args.draws)
    check(not dest.exists(), "results present")
    write(dest, run(args.draws))
    print("REFIT COMPLETE", args.draws, sha(dest))


if __name__ == "__main__":
    main()
