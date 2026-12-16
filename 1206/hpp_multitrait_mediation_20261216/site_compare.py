"""Paired single-mediator and parallel projections for two microbiome sites."""
import time

import numpy as np

from inventory import FAM, STUDY, check, sha, write
from layers import EXTRA, joined, subset
from paths import adjusted, design, grouped, many, orthogonal
from prediction import DEVICE

PAIRS = [("fiber", "fatmass"), ("fiber", "meanCGM"), ("fiber", "lyingDBP"),
         ("upf", "tag492"), ("upf", "sleepHR"), ("upf", "mag")]
SETS = [("reserved", "both"), ("discovery", "both"), ("reserved", "close"),
        ("reserved", "gut"), ("outside", "gut")]


def solver(q, v, g):
    """One diet, >=2 M, one outcome with fully paired resampling."""
    n, p = q.shape
    c = np.column_stack([np.ones(n), orthogonal(q-q.mean(0))*np.sqrt(n)])
    check(c.shape[1] == p, "intercept")
    z = np.column_stack([c, v])
    i, j = np.triu_indices(z.shape[1])
    blocks = grouped(z[:, i]*z[:, j], g, int(g.max()+1))

    def fit(w):
        gram = np.empty((len(w), z.shape[1], z.shape[1]))
        gram[:, i, j] = gram[:, j, i] = w @ blocks
        cc, cx = gram[:, :p, :p], gram[:, :p, p:]
        vv = gram[:, p:, p:]
        sd = np.sqrt(np.diagonal(vv, axis1=1, axis2=2)-cx[:, 0]**2/cc[:, 0, 0, None])
        xx = vv-cx.transpose(0, 2, 1)@np.linalg.pinv(cc, hermitian=True, rcond=1.e-10)@cx
        xx = xx/sd[:, :, None]/sd[:, None, :]
        a = xx[:, 0, 1:-1]/xx[:, 0, 0:1]
        ctot = xx[:, 0, -1]/xx[:, 0, 0]
        conditional = np.linalg.solve(xx[:, :-1, :-1], xx[:, :-1, -1:])[:, :, 0]
        parallel = a*conditional[:, 1:]
        check(np.allclose(parallel.sum(1), ctot-conditional[:, 0], atol=1.e-8), "parallel identity")
        diag = np.diagonal(xx[:, 1:-1, 1:-1], axis1=1, axis2=2)
        b = (xx[:, 1:-1, -1] - a*xx[:, 0, -1:]) / (diag - a*xx[:, 0, 1:-1])
        return a*b, parallel
    return fit


def estimate(t, x, y, mode, more, draws, seed):
    cols = ["gut_"+x, "gut_shannon"]
    if mode != "gut":
        cols = [cols[0], "oral_"+x, cols[1], "oral_shannon"]
    if mode == "close":
        t = t.loc[t.gut_lag.between(1, 60) & t.oral_lag.between(1, 60)
                  & (t.gut_date-t.oral_date).dt.days.abs().le(14)]
    t = t.dropna(subset=[x, *cols, y, *more]+(["device"] if y in DEVICE else []))
    nf = int(t[FAM].nunique())
    if nf < 100:
        return {"status": "low support"}
    u, q, v, g, _ = design(t, x, cols[0], [*cols[1:], y], extra=more, device=y in DEVICE)
    check(u.index.equals(t.index), "same sample")
    fit = solver(q, v, g)
    pt, joint = fit(np.ones((1, nf)))
    rng = np.random.default_rng(seed)
    batches = [fit(rng.multinomial(nf, np.full(nf, 1./nf), size=min(128, draws-j)))
               for j in range(0, draws, 128)]
    boot, together = [np.concatenate(x) for x in zip(*batches, strict=True)]
    check(np.isfinite(boot).all() and np.isfinite(together).all(), "finite estimates")
    tail = .025/(2*len(PAIRS)*(len(cols)-1))
    res = {}
    for j, name in enumerate(cols):
        r = many(q, v[:, 0], v[:, j+1], v[:, -1], g)
        check(abs(pt[0, j]-r["ab"][0]) < 1.e-8, "single replay")
        z = res[name] = dict(a=float(r["a"]), b=float(r["b"][0]), joint=float(r["joint"][0]),
                             ab=float(pt[0, j]), ci=np.quantile(boot[:, j], [.025, .975]).tolist(),
                             parallel=float(joint[0, j]), parallel_ci=np.quantile(together[:, j], [.025, .975]).tolist())
        if j:
            lo, hi = tail, 1-tail
            delta = boot[:, 0]-boot[:, j]
            total = boot[:, 0]+boot[:, j]
            z["diff"] = np.quantile(delta, [lo, hi]).tolist()
            z["sum"] = np.quantile(total, [lo, hi]).tolist()
            z["larger"] = bool(min(z["sum"][0], z["diff"][0]) > 0 or max(z["sum"][1], z["diff"][1]) < 0)
    return dict(n=len(t), families=nf, scores=res, seed=seed, draws=draws,
                rho=np.corrcoef(v[:, 1:-1].T).tolist(), parallel_sum=float(joint.sum()))


def main():
    start = time.monotonic()
    dest = EXTRA/"site_compare.json"
    check(not dest.exists(), "site comparisons exist")
    d, out = joined(), {}
    for j, (role, mode) in enumerate(SETS):
        t, more = subset(d, role)
        results = out[role+"_"+mode] = {}
        for i, (x, y) in enumerate(PAIRS):
            z = results[x+"_"+y] = estimate(t, x, y, mode, more, 9999, 690225+100*j+i)
            if "scores" not in z:
                print(role, mode, y, z["status"])
                continue
            m = list(z["scores"].values())
            print(role, mode, y, z["n"], np.round([p["ab"] for p in m], 4),
                  "".join("+" if p["larger"] else "." for p in m[1:]),
                  np.round([p["parallel"] for p in m], 4), flush=True)
        rows = [p for z in results.values() for p in z.get("scores", {}).values()]
        q = adjusted([p["joint"] for p in rows], size=len(PAIRS)*(2 if mode == "gut" else 4))
        for p, v in zip(rows, q, strict=True):
            p["holm"] = float(v)
    write(dest, dict(results=out, code=sha(STUDY/"site_compare.py"), elapsed=time.monotonic()-start))
    print("SITE COMPARISONS COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
