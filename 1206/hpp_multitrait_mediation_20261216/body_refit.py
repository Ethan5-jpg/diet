"""Refit unconstrained and anthropometry-constrained scores on resampled families."""
import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve

from body_score import BODY, ROLES, XS
from inventory import FAM, STUDY, check, sha, write
from layers import EXTRA, joined
from paths import clipped, orthogonal, zscore
from refit import resample
from scores import EPS, confounders, residual
from transfer import abundance

ROOT = EXTRA/"body_refit_v2"
TARGETS = [("fiber", "fatmass"), ("fiber", "ratio"), ("upf", "tag492"),
           ("upf", "fatmass"), ("fiber", "bmi"), ("upf", "mag")]
LABELS = ["a", "a_locked", "ab", "ab_locked", "shift"]
SEED = 209312


def train(logs, seen, x, body, c):
    sel = np.flatnonzero(seen.mean(0) >= .10)
    check(len(sel) > 5, "training prevalence")
    z = logs[:, sel]
    z -= z.mean(1, keepdims=True)
    sd = z.std(0)
    zz = residual(c, z/sd)
    y = residual(c, zscore(clipped(x)))
    b = residual(c, zscore(clipped(body)))
    constraint = zz.T@b/len(zz)
    gram = zz.T@zz
    gram.flat[::len(gram)+1] += len(zz)
    reg = solve(gram, np.column_stack([zz.T@y, constraint]), assume_a="pos")
    ordinary, multiplier = reg[:, :2], reg[:, 2:]
    restriction = np.linalg.pinv(constraint.T@multiplier, hermitian=True) @ (constraint.T@ordinary)
    special = ordinary-multiplier@restriction
    check(np.max(np.abs(constraint.T@special)) < 1.e-8, "resample constraint")
    coef = np.column_stack([ordinary, special])/sd[:, None]
    return sel, coef-coef.mean(0)


def setup(t):
    groups = pd.factorize(t[FAM])[0]
    frames = []
    for x, y in TARGETS:
        device = y == "mag"
        use = t[[x, y]+(["device"] if device else [])].notna().all(1).to_numpy()
        u = t.loc[use]
        check(u[FAM].nunique() >= 100, "insufficient test families")
        c = confounders(u, np.ones(len(u), bool), device)
        q = orthogonal(c)
        index = np.full(len(t), -1)
        index[use] = np.arange(len(u))
        frames.append((index, u[[x, y]].to_numpy(float), q, XS.index(x)))
    return groups, frames


def evaluate(frames, score, rows):
    out = []
    for index, r, c, k in frames:
        j = index[rows]
        use = j >= 0
        h = j[use]
        v = np.column_stack([r[h], score[rows[use]][:, [k, 2+k]]])
        u = zscore(clipped(v))
        q = c[h]
        x, y, m, g = (u-q@(np.linalg.pinv(q.T@q, hermitian=True)@(q.T@u))).T
        z = np.column_stack([m, g])
        a = (x@z)/(x@x)
        e = z-x[:, None]*a
        ab = a*(e.T@y)/np.sum(e*e, axis=0)
        out.append([*a, *ab, ab[1]-ab[0]])
    return np.array(out)


def prepare():
    d = joined().dropna(subset=["gut_fiber", "gut_upf", *XS])
    check(d.groupby(FAM).role.nunique().max() == 1, "roles")
    a = abundance(d)[0]
    logs = np.log(a+EPS)
    use = d.role.eq("discovery").to_numpy() & d[BODY].notna().all(1).to_numpy()
    t = d.loc[use]
    g = pd.factorize(t[FAM])[0]
    tr = (logs[use], a[use] > 0, t[XS].to_numpy(float), t[BODY].to_numpy(float),
          confounders(t, np.ones(len(t), bool)))
    tests = []
    for role in ROLES:
        use = d.role.eq(role).to_numpy()
        v = d.loc[use].copy()
        ok = (v.base_lean_date.eq(v.base_fatmass_date) & np.isclose(v.base_fatmass, v.fatmass, rtol=1.e-5)
              & v.lean.gt(0) & v.fatmass.gt(0))
        v["ratio"] = np.log(v.fatmass.where(ok)/v.lean.where(ok))
        tests.append((logs[use], *setup(v)))
    return tr, g, tests


def draw(plan, j, half=False):
    tr, families, tests = plan
    rng = np.random.default_rng([SEED, j, int(half)])
    rows = np.arange(len(families))
    if half:
        n = families.max()+1
        rows = rows[rng.permutation(n)[families] < n//2]
    elif j:
        rows = resample(families, rng)
    sel, coef = train(*(v[rows] for v in tr))
    result = []
    for logs, g, frames in tests:
        ix = resample(g, rng) if j and not half else np.arange(len(g))
        result.append(evaluate(frames, logs[:, sel]@coef, ix))
    return np.stack(result)


def verify(cached, point):
    for i, role in enumerate(ROLES):
        r = cached["results"][role]
        for j, (x, y) in enumerate(TARGETS):
            name = x+"_"+y
            z = r["estimates"]
            ref = [z[name+"_"+k][p] for p in ["a", "ab"] for k in ["same", "constrained"]]
            check(np.allclose(point[i, j], [*ref, r["shifts"][name]["value"]], atol=1.e-9),
                  "matching estimates "+name)


def chunks(plan, point, draws, half, fingerprint):
    out = []
    for j in range(1, draws+1, 100):
        end = min(j+100, draws+1)
        tag = ("half" if half else "boot")+"_%04d_%04d" % (j, end-1)
        p, q = ROOT/(tag+".npz"), ROOT/(tag+".json")
        if not q.exists():
            v = np.stack([draw(plan, k, half) for k in range(j, end)])
            np.savez(p, v=v, pt=point)
            write(q, dict(signature=fingerprint, checksum=sha(p), start=j, stop=end, half=half))
        z = json.loads(q.read_bytes())
        check(z == dict(signature=fingerprint, checksum=sha(p), start=j, stop=end, half=half), "prior batch")
        with np.load(p, allow_pickle=False) as data:
            check(np.allclose(data["pt"], point, atol=1.e-9), "batch point")
            out.append(data["v"])
        print(tag, "complete", flush=True)
    arr = np.concatenate(out)
    check(arr.shape == (draws, *point.shape) and np.isfinite(arr).all(), "resampled results")
    return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=1999)
    args = ap.parse_args()
    check(args.draws > 1, "number of repetitions")
    start = time.monotonic()
    ROOT.mkdir(exist_ok=True)
    dest = ROOT/("result_%d.json" % args.draws)
    check(not dest.exists(), "completed previously")
    source = EXTRA/"body_score.json"
    fingerprint = dict(seed=SEED, code=sha(STUDY/"body_refit.py"), body_score_digest=sha(source))
    plan = prepare()
    point = draw(plan, 0)
    verify(json.loads(source.read_bytes()), point)
    print("replayed all endpoints", len(plan[1]), flush=True)
    hs = chunks(plan, point, 200, True, fingerprint)
    boot = chunks(plan, point, args.draws, False, fingerprint)
    results = {}
    for i, role in enumerate(ROLES):
        z = results[role] = {}
        for j, (x, y) in enumerate(TARGETS):
            r = z[x+"_"+y] = {}
            for k, label in enumerate(LABELS):
                r[label] = dict(point=float(point[i, j, k]),
                                boot=np.quantile(boot[:, i, j, k], [.025, .5, .975]).tolist(),
                                half=np.quantile(hs[:, i, j, k], [.025, .5, .975]).tolist())
            print(role, x, y, "ab*", np.round(r["ab_locked"]["boot"], 5),
                  "shift", np.round(r["shift"]["boot"], 5), "half", np.round(r["shift"]["half"], 5))
    write(dest, dict(results=results, **fingerprint, elapsed=time.monotonic()-start, draws=args.draws, halves=200))
    print("BODY REFIT COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
