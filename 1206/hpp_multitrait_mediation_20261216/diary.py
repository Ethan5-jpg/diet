"""Use replicate diary blocks to assess sensitivity to random exposure error.

This is a scenario, not a validation study. Conditional on covariates, equal-length
replicates have the same latent signal, with mutually independent additive errors
independent of the latent exposure, score and phenotype. Systematic diary errors
and genuine dietary changes need not satisfy these conditions.
"""
import time
import numpy as np
import pandas as pd

from features import load
from inventory import FAM, PID, STUDY, check, sha, write
from layers import EXTRA, joined
from paths import clipped, grouped, orthogonal, zscore
from prediction import DEVICE, ORDERS
from scores import confounders

TARGETS = ["fatmass", "vat", "bmi", "sos", "meanCGM", "dayCV", "tag492", "mag", "sleepHR"]


def splits(daily, order):
    t = daily.sort_values([PID, "date"]).copy()
    n = t.groupby(PID).date.transform("size")
    h = n//2
    j = t.groupby(PID).cumcount()
    if order == "chronological":
        a, b = j < h, j >= n-h
    elif order == "alternating":
        a, b = (j < 2*h) & j.mod(2).eq(0), (j < 2*h) & j.mod(2).eq(1)
    else:
        raise ValueError(order)
    ok = h >= 3
    check(not (a & b).any(), "overlapping halves")

    def half(mask):
        u = t.loc[ok & mask]
        z = u.groupby(PID)
        return z.agg(fiber=("density", "mean"), upf=("UPF_lower_pp", "mean"), count=("date", "size"))

    left, right = half(a), half(b)
    check(left.index.equals(right.index) and left["count"].equals(right["count"]),
          "unequal replication weights")
    return left.add_suffix("_A").join(right.add_suffix("_B"))


def block_fit(gram, p):
    """Columns after C: Z=(A+B)/2, D=(A-B)/2, M, Y. Z and D share one scale."""
    cc, cv, vv = gram[:, :p, :p], gram[:, :p, p:], gram[:, p:, p:]
    inv = np.linalg.pinv(cc, rcond=1.e-10, hermitian=True)
    v = vv - cv.transpose(0, 2, 1) @ inv @ cv
    var = np.diagonal(vv, axis1=1, axis2=2) - cv[:, 0, :]**2/cc[:, 0, 0, None]
    ratio = np.sqrt(var[:, 0]/var[:, 3])
    xx, dd, xm, xy = v[:, 0, 0], v[:, 1, 1], v[:, 0, 2], v[:, 0, 3]
    mm, my = v[:, 2, 2], v[:, 2, 3]
    yy = v[:, 3, 3]
    # Cov(A,B | C) = Var(Z | C) - Var(D | C).
    latent = xx-dd
    check((xx > 0).all() and (mm > 0).all() and (yy > 0).all(), "nonpositive variance")
    determinant = latent*(mm*yy-my**2) - xm*(xm*yy-xy*my)+xy*(xm*my-xy*mm)
    valid = (latent > 0.) & (latent*mm > xm**2) & (determinant > 0.)
    naive = xm/xx * (my*xx-xm*xy)/(mm*xx-xm**2) * ratio
    adjusted = np.full(len(xx), np.nan)
    i = valid
    adjusted[i] = xm[i]/latent[i] * (my[i]*latent[i]-xm[i]*xy[i])/(mm[i]*latent[i]-xm[i]**2)*ratio[i]
    return np.column_stack([1.-dd/xx, naive, adjusted, adjusted-naive])


def estimate(c, a, b, m, y, g, draws, seed):
    x, delta = (a+b)*.5, (a-b)*.5
    u = zscore(np.column_stack([x, m, y]))
    u = np.insert(u, 1, (delta-delta.mean())/x.std(ddof=1), axis=1)
    q = orthogonal(c)
    p = q.shape[1]
    basis = (np.ones((len(g), 1)) if p == 1 else
             np.column_stack([np.ones(len(g)), orthogonal(q-q.mean(0))*np.sqrt(len(g))]))
    check(basis.shape[1] == p, "intercept")
    groups = int(g.max()+1)
    z = np.column_stack([basis, u])
    i, j = np.triu_indices(z.shape[1])
    blocks = grouped(z[:, i]*z[:, j], g, groups)

    def solve(w):
        gram = np.empty((len(w), z.shape[1], z.shape[1]))
        gram[:, i, j] = gram[:, j, i] = w @ blocks
        return block_fit(gram, p)

    pt = solve(np.ones((1, groups)))[0]
    rng = np.random.default_rng(seed)
    chunks = []
    for s in range(0, draws, 128):
        w = rng.multinomial(groups, np.full(groups, 1./groups), size=min(128, draws-s))
        chunks.append(solve(w))
    bt = np.vstack(chunks)
    out = dict(n=len(g), families=groups, valid=float(np.isfinite(bt[:, 2]).mean()), draws=draws, seed=seed)
    for k, label in enumerate(["reliability", "naive", "corrected", "difference"]):
        if np.isfinite(pt[k]) and (k < 2 or out["valid"] >= .99):
            out[label] = float(pt[k])
            out[label+"_ci"] = np.nanquantile(bt[:, k], [.025, .975]).tolist()
    return out


def main():
    start = time.monotonic()
    dest = EXTRA/"diary_checked.json"
    check(not dest.exists(), "existing reliability analysis")
    d = joined()
    a = load("days.parquet")
    results = {}
    for split in ["chronological", "alternating"]:
        halves = splits(a, split)
        data = d.join(halves, how="inner")
        check(len(data) == int(d.days.ge(6).sum()), "block alignment")
        for j, role in enumerate(["reserved", "outside", "discovery"]):
            t = data.loc[data.role.eq(role)]
            r = results.setdefault(role, {}).setdefault(split, {})
            for i, (y, x, m) in enumerate(ORDERS):
                if y not in TARGETS:
                    continue
                keys = [x+"_A", x+"_B", m, y]
                z = t.dropna(subset=keys + (["device"] if y in DEVICE else []))
                if z[FAM].nunique() < 100:
                    r[y] = dict(status="low support")
                    continue
                g = pd.factorize(z[FAM])[0]
                cov = confounders(z, np.ones(len(z), dtype=bool), y in DEVICE)
                # The diary blocks remain on their common native scale.
                u, v = z[keys[:2]].to_numpy(float).T
                z1, z2 = clipped(z[[m, y]].to_numpy(float)).T
                f = estimate(cov, u, v, z1, z2, g, 2499 if j == 0 else 1499, 20266100+i+100*j)
                r[y] = f
                if "corrected" in f:
                    print("%-9s %-13s %-10s %4d reliability %.3f raw %+.4f adjusted %+.4f [%+.4f,%+.4f]" % (
                        role, split, y, f["n"], f["reliability"], f["naive"], f["corrected"], *f["corrected_ci"]),
                        flush=True)
                else:
                    print(role, split, y, "insufficient covariance support")
    write(dest, dict(results=results, seconds=time.monotonic()-start, code=sha(STUDY/"diary.py")))
    print("DIARY COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
