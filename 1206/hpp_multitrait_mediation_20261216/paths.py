"""Single-mediator linear projections, family sandwich tests and joint refit bootstrap."""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import qr

from inventory import FAM, check
from scores import confounders


def adjusted(p, method="holm", size=None):
    """Unavailable prespecified tests are assigned p=1, including padding."""
    p = np.asarray(p, dtype=float)
    size = len(p) if size is None else size
    check(size >= len(p), "multiple testing family")
    a = np.r_[np.where(np.isfinite(p), p, 1.), np.ones(size - len(p))]
    check(np.all((a >= 0.) & (a <= 1.)), "p range")
    ix = np.argsort(a, kind="stable")
    ordered = a[ix]
    if method == "holm":
        q = np.maximum.accumulate(ordered * np.arange(size, 0, -1))
    elif method == "bh":
        q = np.minimum.accumulate((ordered * size / np.arange(1, size+1))[::-1])[::-1]
    else:
        raise ValueError(method)
    r = np.empty(size)
    r[ix] = np.minimum(q, 1.)
    return r[:len(p)]


def clipped(v, training=None, winsor=True):
    t = v if training is None else v[training]
    if winsor:
        v = np.clip(v, *np.quantile(t, [.01, .99], axis=0))
    return v


def zscore(a):
    s = a.std(axis=0, ddof=1)
    check(np.min(s) > 1.e-11, "degenerate variables")
    return (a - a.mean(0)) / s


def orthogonal(c):
    """Orthonormal span; rank deficiency from absent categories is allowed."""
    q, r, _ = qr(c, pivoting=True, mode="economic")
    k = int((np.abs(np.diag(r)) > 1.e-10 * abs(r[0, 0])).sum())
    return q[:, :k]


def grouped(s, g, n):
    s = np.atleast_2d(s)
    return np.column_stack([np.bincount(g, weights=v, minlength=n) for v in s.T])


def family_test(est, infl, g, groups, k):
    n = len(g)
    fac = (groups / (groups - 1.)) * ((n - 1.) / (n - k))
    u = grouped(infl, g, groups) * np.sqrt(fac)
    se = np.sqrt(np.sum(u*u, axis=0))
    p = 2 * stats.t.sf(np.abs(est) / np.maximum(1.e-15, se), groups-1)
    return p, se, u


def many(q, x, m, ys, g):
    """One X and M with one or many complete outcomes on the same rows."""
    ng = int(g.max()+1)
    k = q.shape[1]
    v = np.column_stack([x, m, ys])
    v -= q @ (q.T @ v)
    x, m, y = v[:, 0], v[:, 1], v[:, 2:]
    xx = x @ x
    check(xx > 1.e-9 and ng > k+3, "insufficient residual X")
    a = (x @ m) / xx
    e = m - a*x
    ee = e @ e
    check(ee > 1.e-9, "insufficient residual M")
    b = (e @ y) / ee
    c = (x @ y) / xx
    ab = a * b
    direct = c - ab
    short = y - x[:, None]*c
    long = short - e[:, None]*b
    check(np.max(np.abs(m @ long)) < 1.e-6 and np.max(np.abs(x @ long)) < 1.e-6, "normal equations")
    pa, sa, ua = family_test(a, (e*x/xx)[:, None], g, ng, k+1)
    pb, sb, ub = family_test(b, long * (e/ee)[:, None], g, ng, k+2)
    pc, sc, uc = family_test(c, short * (x/xx)[:, None], g, ng, k+1)
    _, sd, _ = family_test(direct, long * (x/xx - a*e/ee)[:, None], g, ng, k+2)
    sab = np.sqrt(((ua*b + ub*a)**2).sum(0))
    return dict(a=a, b=b, ab=ab, total=c, direct=direct, sa=sa[0], sb=sb, sab=sab, sc=sc,
                sd=sd, pa=pa[0], pb=pb, pc=pc, joint=np.maximum(pa[0], pb),
                rho0=(e @ y)/np.sqrt(ee*(short**2).sum(0)),
                r_xm=(x @ m) / np.sqrt(xx * (m @ m)))


def design(d, x, m, ys, *, device=False, extra=(), winsor=True, method="z", c_more=None):
    if isinstance(ys, str):
        ys = [ys]
    required = [x, m, *ys, *extra]
    a = d[required].to_numpy(float)
    use = np.isfinite(a).all(1)
    if device:
        use &= d.device.notna().to_numpy()
    if c_more is not None:
        use &= np.isfinite(c_more).all(1)
    t = d.loc[use]
    a = a[use]
    c = confounders(t, np.ones(len(t), dtype=bool), device)
    if c_more is not None:
        c = np.column_stack([c, c_more[use]])
    if extra:
        w = clipped(a[:, -len(extra):], winsor=winsor)
        c = np.column_stack([c, (w-w.mean(0))/np.maximum(w.std(0), 1.e-8)])
    raw = a[:, :2+len(ys)]
    if method == "rank":
        raw = stats.norm.ppf((stats.rankdata(raw, axis=0)-.5)/len(raw))
    else:
        raw = clipped(raw, winsor=winsor)
    v = zscore(raw)
    g = pd.factorize(t[FAM], sort=False)[0]
    check(g.min() >= 0 and np.isfinite(c).all(), "design inputs")
    return t, orthogonal(c), v, g, raw.std(0, ddof=1)


def path(d, x, m, y, *, draws=0, seed=20261216, **opts):
    t, q, v, g, scale = design(d, x, m, [y], **opts)
    z = many(q, *v.T, g)
    z = {k: float(np.asarray(val).reshape(-1)[0]) for k, val in z.items()}
    z.update(n=len(t), families=int(g.max()+1), rank=q.shape[1],
             per_unit=z["ab"]*scale[2]/scale[0], total_per_unit=z["total"]*scale[2]/scale[0])
    if draws:
        b = bootstrap(q, v, g, draws, seed)
        for name in ["ab", "total", "direct", "unit", "a", "b"]:
            ci = np.quantile(b[name][:, 0], [.025, .975])
            z["ci_" + name] = (ci * (scale[2]/scale[0] if name == "unit" else 1.)).tolist()
    return z


def gram_fit(gram, p):
    """Solve all paths on a resampled cross-product; standardize on resampled rows."""
    cc = gram[:, :p, :p]
    cx = gram[:, :p, p:]
    xx = gram[:, p:, p:]
    inv = np.linalg.pinv(cc, rcond=1.e-10, hermitian=True)
    cross = xx - (cx.transpose(0, 2, 1) @ inv) @ cx
    var = np.diagonal(xx, axis1=1, axis2=2) - cx[:, 0, :]**2 / cc[:, 0, 0, None]
    check(var.min() > 1.e-10, "zero resample variance")
    ax = cross[:, 0, 1:2] / cross[:, 0, 0:1]
    b = (cross[:, 1, 2:] - ax * cross[:, 0, 2:]) / (cross[:, 1, 1:2] - ax * cross[:, 0, 1:2])
    t = cross[:, 0, 2:] / cross[:, 0, 0:1]
    ratio = np.sqrt(var[:, 0:1] / var[:, 2:])
    return dict(a=ax*np.sqrt(var[:, 0:1]/var[:, 1:2]), b=b*np.sqrt(var[:, 1:2]/var[:, 2:]),
                ab=ax*b*ratio, unit=ax*b, total=t*ratio, direct=(t-ax*b)*ratio)


def bootstrap(q, v, g, draws, seed):
    """Condition on the fitted score and clipping thresholds. Refit on whole families."""
    n = len(v)
    groups = int(g.max()+1)
    # Keep the intercept as the first column for resampled variance calculations.
    contrast = orthogonal(q - q.mean(0, keepdims=True))
    c = np.column_stack([np.ones(n), contrast * np.sqrt(n)])
    check(c.shape[1] == q.shape[1], "intercept recovery")
    u = np.column_stack([c, v])
    dim = u.shape[1]
    ii, jj = np.triu_indices(dim)
    rows = grouped(u[:, ii]*u[:, jj], g, groups)
    rng = np.random.default_rng(seed)
    chunks = []
    for start in range(0, draws, 128):
        batch = min(draws-start, 128)
        w = rng.multinomial(groups, np.full(groups, 1./groups), size=batch)
        gram = np.zeros((batch, dim, dim))
        gram[:, ii, jj] = gram[:, jj, ii] = w @ rows
        chunks.append(gram_fit(gram, c.shape[1]))
    return {key: np.concatenate([r[key] for r in chunks]) for key in chunks[0]}


def paired(d, x, m, y, anchor="meanCGM", draws=4999, seed=20261219):
    t, q, v, g, _ = design(d, x, m, [y, anchor], device=True)
    result = many(q, v[:, 0], v[:, 1], v[:, 2:], g)
    pt = result["ab"]
    boot = bootstrap(q, v, g, draws, seed)["ab"]
    diff, total = boot[:, 0]-boot[:, 1], boot[:, 0]+boot[:, 1]
    gap = np.abs(boot[:, 0])-np.abs(boot[:, 1])
    return dict(n=len(t), families=int(g.max()+1), target=float(pt[0]), anchor=float(pt[1]),
                gap=float(abs(pt[0])-abs(pt[1])), gap_ci=np.quantile(gap, [.025, .975]).tolist(),
                gap_sim=np.quantile(gap, [.005, .995]).tolist(),
                minus_sim=np.quantile(diff, [.0025, .9975]).tolist(),
                plus_sim=np.quantile(total, [.0025, .9975]).tolist())
