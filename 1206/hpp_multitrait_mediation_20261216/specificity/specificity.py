"""Post hoc benchmark for the specificity of anthropometric constraints."""
import argparse
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np
import pandas as pd
from scipy.linalg import solve

from body_score import BODY, ROLES, XS, project
from compare_runs import compare
from inventory import FAM, STUDY, WORK, check, sha, write
from layers import EXTRA, joined, subset
from longitudinal import SHIFT, differences
from paths import adjusted, bootstrap, clipped, design, family_test, many, orthogonal, zscore
from scores import clr, confounders, residual
from transfer import abundance, second
from workflow import sources

REPS = 4999
DIRECTIONS = 100
BASE_HASH = "d56aab9907dd4e504816ca60730cf2ead0be95411748389f8963279f0101c0b6"
OUT = Path("specificity")/"summary.json"


def rotation(z, x, u, v, seed, directions=DIRECTIONS):
    """Match training moments in the residualized CLR span. Columns are coefficients."""
    n, p = z.shape
    g = z.T@z
    # P_Z x, on the numerical column space. CLR has at least one linear constraint.
    px = np.linalg.pinv(g, rcond=1.e-10, hermitian=True)@(z.T@x)
    check(np.linalg.norm(z.T@(x-z@px)) < 1.e-6*max(1., np.linalg.norm(z.T@x)), "projection")
    k = np.column_stack([u, px])
    h = z@k
    check(np.linalg.matrix_rank(h) == 2, "moment rank")
    inv = np.linalg.pinv(h, rcond=1.e-10)
    center = k@(inv@(z@v))
    radius = np.linalg.norm(z@(v-center))
    check(radius > 1.e-9, "no directions left")
    rng = np.random.default_rng(seed)
    w = solve(g+n*np.eye(p), z.T@rng.normal(size=(n, directions)), assume_a="pos")
    w -= k@(inv@(z@w))
    norm = np.linalg.norm(z@w, axis=0)
    check(norm.min() > 1.e-9, "collapsed reference")
    w *= radius/norm
    refs = center[:, None] + np.column_stack([w, -w])
    a, b = z@v, z@refs
    def moments(m):
        return np.vstack([(m*m).sum(0), x@m, (z@u)@m, np.square(x[:, None]-m).sum(0)])
    err = np.max(np.abs(moments(b)-moments(a[:, None])))/n
    check(err < 1.e-8, "mismatched training moments")
    return refs, dict(directions=directions, controls=2*directions, error_per_row=float(err),
                      fraction_rotated=float(radius**2/(a@a)), design_rank=int(np.linalg.matrix_rank(g)))


def train(t, a, x, seed, directions=DIRECTIONS):
    check(t.role.eq("discovery").all() and len(t) == len(a), "training data")
    sel = np.flatnonzero((a > 0).mean(0) >= .10)
    c = confounders(t, np.ones(len(t), bool))
    f = clipped(t[x].to_numpy(float))
    f = residual(c, (f-f.mean())/f.std())
    z = clr(a, sel)
    scale = z.std(0)
    check(np.min(scale) > 1.e-9, "training variation")
    z = residual(c, z/scale)
    b = residual(c, zscore(clipped(t[BODY].to_numpy(float))))
    cross = z.T@b/len(z)
    coef = solve(z.T@z+len(z)*np.eye(z.shape[1]), np.column_stack([z.T@f, cross]), assume_a="pos")
    u, aux = coef[:, 0], coef[:, 1:]
    v = u-aux@(np.linalg.pinv(cross.T@aux, rcond=1.e-10, hermitian=True)@(cross.T@u))
    check(np.max(np.abs(cross.T@v)) < 1.e-8, "constraint")
    w, meta = rotation(z, f, u, v, seed, directions)
    meta.update(n=len(z), families=int(t[FAM].nunique()), species=len(sel),
                training_correlations=np.corrcoef([f, z@u, z@v]).tolist())
    return sel, np.column_stack([u, v, w])/scale[:, None], meta


def project_all(data, ab, later, x, seed, directions=DIRECTIONS):
    check(data.index.is_unique and data[FAM].notna().all(), "missing family")
    check(data.groupby(FAM).role.nunique().max() == 1, "family overlap")
    tr = (data.role.eq("discovery") & data[BODY+XS].notna().all(axis=1)).to_numpy()
    te = data.role.isin(ROLES).to_numpy()
    t, out = data.loc[tr], data.loc[te].copy()
    sel, w, meta = train(t, ab[tr], x, seed, directions)
    z = clr(ab[te], sel)
    scores = z@w
    standard = lambda s: (s-s.mean(0))/s.std(0)
    ref = project(t, ab[tr], ab[te], x)[:, [0, 2]]
    check(np.allclose(standard(ref), standard(scores[:, :2]), atol=1.e-9, rtol=1.e-8), "body replay")
    paired = out.r_ordered.to_numpy()
    check(len(later) == int(paired.sum()), "missing repeat profile")
    out["usual"], out["target"] = scores[:, 0], scores[:, 1]
    delta = (clr(later, sel)-z[paired])@w[:, :2]
    out.loc[paired, "du"], out.loc[paired, "dv"] = delta[:, 0], delta[:, 1]
    check(np.isfinite(scores).all() and np.isfinite(delta).all(), "nonfinite scores")
    return out, scores, meta


def boot_matrix(q, x, m, y, g, draws, seed):
    """Each column of m is used separately with the same covariates, outcome and draws."""
    n, k = q.shape
    h = g.max()+1
    c = np.column_stack([np.ones(n), orthogonal(q-q.mean(0))*np.sqrt(n)])
    check(c.shape == (n, k), "rank")
    t = np.column_stack([c, x, y])
    # Only the diagonal of M'M is needed. Never fit a joint model of the rotated scores.
    tt = (t[:, :, None]*t[:, None, :]).reshape(n, -1)
    tm = np.empty((n, k+3, m.shape[1]))
    np.multiply(t[:, :, None], m[:, None, :], out=tm[:, :-1])
    tm[:, -1] = m*m
    rng = np.random.default_rng(seed)
    results = []
    for i in range(0, draws, 64):
        b = min(64, draws-i)
        weights = rng.multinomial(h, np.full(h, 1./h), size=b)[:, g].copy(order="C")
        a = (weights@tt).reshape(b, k+2, k+2)
        z = (weights@tm.reshape(n, -1)).reshape(b, k+3, m.shape[1])
        inv = np.linalg.pinv(a[:, :k, :k], hermitian=True, rcond=1.e-10)
        at = a[:, k:, :k]@inv
        s = a[:, k:, k:]-at@a[:, :k, k:]
        r = z[:, k:k+2]-at@z[:, :k]
        mm = z[:, -1]-(z[:, :k]*(inv@z[:, :k])).sum(1)
        vx = a[:, k, k]-a[:, 0, k]**2/a[:, 0, 0]
        vy = a[:, -1, -1]-a[:, 0, -1]**2/a[:, 0, 0]
        vm = z[:, -1]-z[:, 0]**2/a[:, 0, 0, None]
        slope = r[:, 0]/s[:, 0, 0, None]
        den = mm-slope*r[:, 0]
        check(min(vx.min(), vy.min(), vm.min(), den.min()) > 1.e-9, "degenerate draw")
        beta = (r[:, 1]-slope*s[:, 0, 1, None])/den
        results.append(np.stack([slope*np.sqrt(vx[:, None]/vm),
                                 slope*beta*np.sqrt((vx/vy)[:, None])], axis=1))
    return np.concatenate(results)


def interval(values, size=1):
    return np.quantile(values, [.025/size, 1-.025/size]).tolist()


def evaluate(out, scores, role, x, y, paired, seed, draws=REPS):
    fields = [x, y]+(["fatmass", "meanCGM", "device"] if paired else [])
    ok = (out.role.eq(role) & out[fields].notna().all(1)).to_numpy()
    t = out.loc[ok]
    check(t[FAM].nunique() >= 100, "insufficient support")
    sub, q, v, g, _ = design(t, x, "usual", y, device=paired)
    check(sub.index.equals(t.index), "subset")
    m = zscore(clipped(scores[ok]))
    check(np.allclose(m[:, 0], v[:, 1]), "score alignment")
    u = np.column_stack([v[:, 0], v[:, 2], m])
    u -= q@(q.T@u)
    a = u[:, 0]@u[:, 2:]/(u[:, 0]@u[:, 0])
    resid = u[:, 2:]-u[:, 0, None]*a
    prod = a*(u[:, 1]@resid)/np.square(resid).sum(0)
    boot = boot_matrix(q, v[:, 0], m, v[:, 2], g, draws, seed)
    for j in [0, 1, m.shape[1]-1]:
        one = np.column_stack([v[:, 0], m[:, j], v[:, 2]])
        b = bootstrap(q, one, g, draws, seed)
        direct = many(q, *one.T, g)
        for i, (key, ref) in enumerate([("a", a), ("ab", prod)]):
            check(np.allclose(b[key][:, 0], boot[:, i, j], atol=1.e-9, rtol=1.e-8), "bootstrap mismatch")
            check(np.allclose(direct[key], ref[j], atol=1.e-9, rtol=1.e-8), "point mismatch")
    ans = dict(n=len(t), families=int(g.max()+1))
    for i, (key, ref) in enumerate([("a", a), ("ab", prod)]):
        diff = boot[:, i, 1]-boot[:, i, 2:].mean(1)
        ans[key] = dict(usual=float(ref[0]), target=float(ref[1]), mean=float(ref[2:].mean()),
                        references=interval(ref[2:]), diff=float(ref[1]-ref[2:].mean()),
                        simultaneous=interval(diff, 8))
    return ans


def tracking(test, x, seed, draws=REPS):
    t, extra = subset(test, "holdouts")
    d = differences(t).dropna(subset=["du", "dv", "d_"+x, *extra, *SHIFT])
    check(d[FAM].nunique() >= 100, "repeated support")
    ans = dict(n=len(d), families=int(d[FAM].nunique()))
    b = []
    for col in ["du", "dv"]:
        sub, q, v, g, _ = design(d, "d_"+x, col, [], extra=[*extra, *SHIFT])
        check(sub.index.equals(d.index), "repeated subset")
        xx, mm = (v-q@(q.T@v)).T
        coef = xx@mm/(xx@xx)
        score = (xx*(mm-coef*xx)/(xx@xx))[:, None]
        p = family_test(coef, score, g, ans["families"], q.shape[1]+1)[0][0]
        b.append(bootstrap(q, v, g, draws, seed)["a"][:, 0])
        ans[col] = dict(a=float(coef), p=float(p), interval=interval(b[-1]))
    ans.update(diff=ans["dv"]["a"]-ans["du"]["a"], simultaneous=interval(b[1]-b[0], 2))
    return ans


def run():
    dest = WORK/OUT
    check(not dest.exists(), "extension already present")
    base = json.loads((EXTRA/"body_score.json").read_bytes())
    d = joined().dropna(subset=["gut_fiber", "gut_upf", *XS])
    ab, taxa = abundance(d)
    later = second(d.loc[d.r_ordered & d.role.isin(ROLES)], taxa)
    rows, changes, training = {}, {}, {}
    for ix, x in enumerate(XS):
        t, scores, meta = project_all(d, ab, later, x, 638701+ix)
        check(meta["n"] == base["training"], "training support")
        training[x] = meta
        print("TRAIN", x, meta["n"], meta["species"], meta["error_per_row"], meta["fraction_rotated"])
        changes[x] = tracking(t, x, 617718+ix)
        cases = [("fatmass", False, 0), ("fatmass", True, 1), ("meanCGM", True, 1)] if x == "fiber" else [
            ("tag492", False, 2)]
        for j, role in enumerate(ROLES):
            for y, paired, code in cases:
                label = role[0]+"_"+y+("_pair" if paired else "")
                z = evaluate(t, scores, role, x, y, paired, 701325+20*j+code)
                if not paired:
                    for name, method in [("usual", "same"), ("target", "constrained")]:
                        r = base["results"][role]["estimates"][x+"_"+y+"_"+method]
                        check(z["n"] == r["n"] and all(abs(z[k][name]-r[k]) < 1.e-8 for k in ["a", "ab"]),
                              "original estimates")
                for key in ["a", "ab"]:
                    q = z[key]
                    print("%-14s %4d %2s U%+.5f V%+.5f ref%+.5f [%+.5f,%+.5f] diff%+.5f sim[%+.5f,%+.5f]" %
                          (label, z["n"], key, q["usual"], q["target"], q["mean"], *q["references"],
                           q["diff"], *q["simultaneous"]), flush=True)
                rows[label] = z
    check(len(rows) == 8 and len(changes) == 2, "missing tests")
    for c in ["r_", "o_"]:
        u, v = [rows[c+y+"_pair"] for y in ["fatmass", "meanCGM"]]
        check(u["n"] == v["n"] and compare(u["a"], v["a"]) > 0, "paired alignment")
    tests = [r[k] for r in changes.values() for k in ["du", "dv"]]
    for k, q in zip(tests, adjusted([v["p"] for v in tests]), strict=True):
        k["holm"] = float(q)
    for x, z in changes.items():
        print("CHANGE", x, z["n"], z["families"])
        for k in ["du", "dv"]:
            r = z[k]
            print(k, "%+.5f [%+.5f,%+.5f] H%.6g" % (r["a"], *r["interval"], r["holm"]))
        print("difference %+.5f [%+.5f,%+.5f]" % (z["diff"], *z["simultaneous"]))
    dest.parent.mkdir(mode=0o700, exist_ok=True)
    write(dest, dict(training=training, estimates=rows, changes=changes, draws=REPS,
                     source=sha(HERE/"sha256.json"), parent=BASE_HASH))
    print("SPECIFICITY COMPLETE", sha(dest))


def verify():
    check(sha(STUDY/"sha256.json") == BASE_HASH, "parent version")
    sources()
    m = json.loads((HERE/"sha256.json").read_bytes())
    check(set(m) == {"specificity.py", "test_specificity.py", "README.md"}, "extension contents")
    check(all(sha(HERE/k) == v for k, v in m.items()), "extension version")
    print("EXTENSION VERIFIED", sha(HERE/"sha256.json"))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--verify", action="store_true")
    opt = parser.parse_args()
    verify()
    if opt.compare:
        check(opt.compare.is_absolute() and opt.compare.resolve() != WORK.resolve(), "different runs required")
        first, last = [json.loads((folder/OUT).read_bytes()) for folder in (opt.compare, WORK)]
        check(first["source"] == sha(HERE/"sha256.json"), "comparison version")
        print("EXTENSION REPRODUCED", compare(first, last), "numeric entries", sha(WORK/OUT))
    elif not opt.verify:
        run()
