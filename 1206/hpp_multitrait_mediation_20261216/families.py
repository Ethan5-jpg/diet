"""Compare people in the same known family group using orthonormal contrasts."""
import time
import numpy as np
import pandas as pd
from scipy.linalg import helmert

from inventory import FAM, STUDY, check, sha, write
from layers import EXTRA, joined, subset
from paths import adjusted, clipped, grouped, many, orthogonal, path, zscore
from prediction import DEVICE, ORDERS
from scores import confounders

TESTS = ["bmi", "waist", "fatmass", "vat", "sos", "meanCGM", "dayCV", "tag492", "sleepHR", "mag"]


def within(mat, g):
    """Remove one mean per group; no assumption that group members are co-resident."""
    z, ids = [], []
    for k in range(int(g.max()+1)):
        v = mat[g == k]
        check(len(v) > 1, "singleton")
        z.append(helmert(len(v), full=False)@v)
        ids.extend([k]*(len(v)-1))
    return np.vstack(z), np.asarray(ids)


def family_boot(q, v, g, draws, seed):
    # Retain original (marginal) participant scales, fixed across group replicates.
    a = np.column_stack([q*np.sqrt(len(q)), v])
    i, j = np.triu_indices(a.shape[1])
    n = int(g.max()+1)
    rows = grouped(a[:, i]*a[:, j], g, n)
    p = q.shape[1]
    rng = np.random.default_rng(seed)
    out = []
    for it in range(0, draws, 128):
        w = rng.multinomial(n, np.full(n, 1./n), size=min(128, draws-it))
        gram = np.empty((len(w), a.shape[1], a.shape[1]))
        gram[:, i, j] = gram[:, j, i] = w@rows
        cc, cx, xx = gram[:, :p, :p], gram[:, :p, p:], gram[:, p:, p:]
        v0 = xx-cx.transpose(0, 2, 1)@np.linalg.pinv(cc, hermitian=True, rcond=1.e-10)@cx
        f = v0[:, 0, 1]/v0[:, 0, 0]
        b = (v0[:, 1, 2]-f*v0[:, 0, 2])/(v0[:, 1, 1]-f*v0[:, 0, 1])
        out.append(np.column_stack([f, b, f*b]))
    return np.quantile(np.vstack(out), [.025, .975], axis=0)


def family_fit(t, x, m, y, more, draws, seed):
    device = y in DEVICE
    cols = [x, m, y]
    z = t.dropna(subset=[*cols, *more] + (["device"] if device else []))
    z = z.loc[z[FAM].duplicated(keep=False)]
    g = pd.factorize(z[FAM])[0]
    n = len(np.unique(g))
    r = dict(n=len(z), families=n)
    if n < 100:
        return dict(**r, status="low support")
    a = zscore(clipped(z[cols].to_numpy(float)))
    w = confounders(z, np.ones(len(z), dtype=bool), device)
    w = np.column_stack([w, z[more].to_numpy(float)])
    obs, group = within(np.column_stack([w, a]), g)
    q, v = orthogonal(obs[:, :-3]), obs[:, -3:]
    check(len(v) == len(z)-n, "family rank")
    ab = many(q, *v.T, group)
    ab = {k: float(np.asarray(v).ravel()[0]) for k, v in ab.items()}
    if draws:
        ci = family_boot(q, v, group, draws, seed)
        for k, name in enumerate(["a", "b", "ab"]):
            ab["ci_"+name] = ci[:, k].tolist()
    r.update(contrasts=len(v), rank=q.shape[1], conditional=ab,
             unconditioned=path(z, x, m, y, extra=more, device=device))
    return r


def main():
    start = time.monotonic()
    dest = EXTRA/"families.json"
    check(not dest.exists(), "group analysis exists")
    data = joined()
    results = {}
    for j, role in enumerate(["reserved", "outside", "discovery", "holdouts", "all"]):
        d, more = subset(data, role)
        r = results[role] = {}
        for i, (y, x, m) in enumerate(ORDERS):
            if y in TESTS:
                r[y] = family_fit(d, x, m, y, more, 3999, 20266517+j*100+i)
        h = adjusted([z.get("conditional", {}).get("joint", 1.) for z in r.values()])
        for (y, z), p in zip(r.items(), h, strict=True):
            if "conditional" not in z:
                continue
            b = z["conditional"]
            b["holm"] = float(p)
            print("%-9s %-10s %4d %4d marginal%+.4f within a%+.4f b%+.4f ab%+.4f [%+.4f,%+.4f] P%.3g H%.3g" % (
                role, y, z["n"], z["families"], z["unconditioned"]["ab"], b["a"], b["b"], b["ab"],
                *b["ci_ab"], b["joint"], b["holm"]), flush=True)
    write(dest, dict(results=results, seconds=time.monotonic()-start, code=sha(STUDY/"families.py")))
    print("FAMILIES COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
