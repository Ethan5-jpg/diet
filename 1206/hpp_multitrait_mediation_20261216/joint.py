"""Paired outcome contrasts and joint linear projections for two correlated diet scores."""
import time

import numpy as np
import pandas as pd

from inventory import FAM, STUDY, check, sha, write
from layers import EXTRA, joined, subset
from paths import clipped, grouped, orthogonal, zscore
from prediction import DEVICE
from scores import confounders

EXPOSURES = ["fiber", "upf"]
MEDIATORS = ["gut_fiber", "gut_upf"]
TRAITS = ["fatmass", "vat", "bmi", "waist", "sos", "tag492", "sleepHR", "mag", "meanCGM", "daySD", "dayCV"]
PAIRS = [
    ("fatmass", "mag"), ("fatmass", "tag492"), ("fatmass", "sleepHR"),
    ("fatmass", "meanCGM"), ("mag", "meanCGM"), ("tag492", "mag"), ("sleepHR", "mag"),
    ("fatmass", "daySD"), ("fatmass", "dayCV"),
]


def multi_fit(gram, p):
    """Columns after C are two X, two M, one or more Y. Each resample is re-standardized."""
    cc, cx, xx = gram[:, :p, :p], gram[:, :p, p:], gram[:, p:, p:]
    inv = np.linalg.pinv(cc, rcond=1.e-10, hermitian=True)
    v = xx - cx.transpose(0, 2, 1) @ inv @ cx
    sig = np.sqrt(np.diagonal(xx, axis1=1, axis2=2) - cx[:, 0, :]**2 / cc[:, 0, 0, None])
    v = v/sig[:, :, None]/sig[:, None, :]
    z = np.linalg.solve(v[:, :2, :2], v[:, :2, 2:])
    a, total = z[:, :, :2], z[:, :, 2:]
    partial = np.linalg.solve(v[:, :4, :4], v[:, :4, 4:])
    direct, b = partial[:, :2], partial[:, 2:]
    via = a[:, :, :, None]*b[:, None, :, :]
    summed = via.sum(2)
    check(np.isfinite(summed).all() and np.allclose(summed, total-direct, atol=1.e-8),
          "two-mediator projection identity")
    # Also retain each matched X,M analysis on the very same subjects with the same C.
    univariate = []
    for i, j in [(0, 2), (1, 3)]:
        ax = v[:, i, j]/v[:, i, i]
        by = (v[:, j, 4:]-ax[:, None]*v[:, i, 4:])/(v[:, j, j]-ax*v[:, i, j])[:, None]
        univariate.append(ax[:, None]*by)
    uni = np.stack(univariate, axis=1)
    return dict(a=a, b=b, via=via, joint=summed, total=total, direct=direct, single=uni)


def group_products(c, u, g):
    q = orthogonal(c)
    basis = np.column_stack([np.ones(len(g)), orthogonal(q-q.mean(0))*np.sqrt(len(g))])
    check(basis.shape[1] == q.shape[1], "intercept recovery")
    z = np.column_stack([basis, u])
    i, j = np.triu_indices(z.shape[1])
    blocks = grouped(z[:, i]*z[:, j], g, int(g.max()+1))

    def solve(w):
        gram = np.empty((len(w), z.shape[1], z.shape[1]))
        gram[:, i, j] = gram[:, j, i] = w @ blocks
        return multi_fit(gram, q.shape[1])
    return solve


def joint_sample(d, cols, more, device, draws, seed):
    required = EXPOSURES+MEDIATORS+cols
    t = d.dropna(subset=required + more + (["device"] if device else []))
    if t[FAM].nunique() < 100:
        return dict(status="low support", n=len(t), families=int(t[FAM].nunique())), None, None
    mix = confounders(t, np.ones(len(t), dtype=bool), device=device)
    c = np.column_stack([mix, t[more].to_numpy(float)])
    u = zscore(clipped(t[required].to_numpy(float)))
    g = pd.factorize(t[FAM])[0]
    groups = int(g.max()+1)
    check(groups >= 100 and np.isfinite(u).all(), "joint sample support")
    solve = group_products(c, u, g)
    pt = solve(np.ones((1, groups)))
    rng = np.random.default_rng(seed)
    chunks = []
    for j in range(0, draws, 128):
        w = rng.multinomial(groups, np.full(groups, 1./groups), size=min(128, draws-j))
        chunks.append(solve(w))
    boot = {k: np.concatenate([x[k] for x in chunks]) for k in pt}
    cor = np.corrcoef(u[:, :4].T)
    return dict(n=len(t), families=groups, corr=cor.tolist(), seed=seed, draws=draws), pt, boot


def summary(est, boot, count):
    a = .025/count
    return dict(value=est[0].tolist(), ci=np.quantile(boot, [.025, .975], axis=0).tolist(),
                simultaneous=np.quantile(boot, [a, 1.-a], axis=0).tolist())


def compare(z):
    """Orient X as low fibre and higher UPF. Direction is specified; no data-driven sign switches."""
    low_f, upf = -z[:, 0], z[:, 1]
    return np.column_stack([
        low_f[:, 0]-low_f[:, 1], upf[:, 0]-upf[:, 1],
        low_f[:, 0]-upf[:, 0], low_f[:, 1]-upf[:, 1],
        (low_f[:, 0]-low_f[:, 1])-(upf[:, 0]-upf[:, 1]),
    ])


def main():
    start = time.monotonic()
    dest = EXTRA/"joint.json"
    check(not dest.exists(), "joint comparisons already computed")
    results = {}
    data = joined()
    for j, role in enumerate(["reserved", "outside", "discovery"]):
        d, more = subset(data, role)
        seed = 20263310 + 1000*j
        draws = 9999 if role == "reserved" else 4999
        singles, pairs = {}, {}
        for i, y in enumerate(TRAITS):
            z, pt, bt = joint_sample(d, [y], more, y in DEVICE, draws, seed+i)
            if pt is None:
                singles[y] = z
                print(role, y, z["status"], flush=True)
                continue
            for k in pt:
                z[k] = summary(pt[k], bt[k], len(TRAITS)*pt[k][0].size)
            singles[y] = z
            print("%s %s %d single %.4f %.4f joint %.4f %.4f parts %.4f %.4f %.4f %.4f" % (
                role, y, z["n"], *pt["single"].ravel(), *pt["joint"].ravel(), *pt["via"].ravel()), flush=True)
        for i, cols in enumerate(PAIRS):
            z, pt, bt = joint_sample(d, list(cols), more, bool(set(cols) & DEVICE), draws, seed+100+i)
            if pt is None:
                pairs["_".join(cols)] = z
                print(role, "_".join(cols), z["status"], flush=True)
                continue
            for kind in ("single", "joint"):
                z[kind] = summary(pt[kind], bt[kind], len(PAIRS)*4)
                z[kind+"_contrasts"] = summary(compare(pt[kind]), compare(bt[kind]), len(PAIRS)*5)
                z[kind+"_gap"] = summary(np.diff(np.abs(pt[kind][:, :, ::-1]), axis=2)[:, :, 0],
                                         np.diff(np.abs(bt[kind][:, :, ::-1]), axis=2)[:, :, 0], len(PAIRS)*2)
            name = "_".join(cols)
            pairs[name] = z
            print(role, name, z["n"], np.round(z["single_contrasts"]["value"], 4).tolist(),
                  np.round(z["joint_contrasts"]["value"], 4).tolist(), flush=True)
        results[role] = dict(traits=singles, pairs=pairs)
    write(dest, dict(results=results, seconds=time.monotonic()-start, code=sha(STUDY/"joint.py")))
    print("JOINT COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
