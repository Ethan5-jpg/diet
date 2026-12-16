"""Trait-wise and multivariate extension of the locked HPP phenome screen.

Run from the parent source directory with a separate private W:
    python -B profiles/sweep.py
    python -B profiles/sweep.py --check
Read only previously prepared HPP inputs. No participant outputs in the source tree.
This is an exploratory reuse of both evaluation panels. No selection by evaluation p value.
"""
import os
from pathlib import Path
import sys
import argparse
import json
import hashlib

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import norm

import integrity
from body_score import BODY, project
from breadth import SOURCES, assemble, group
from inventory import FAM, PID, STUDY, WORK, check, sha, write
from layers import BEHAV, MED, FOLD, joined
from paths import adjusted, clipped, zscore, many, orthogonal
from scores import X_NAMES, confounders
from screen import matrices
from transfer import abundance

EVAL = ("reserved", "outside")
METHOD = ("ordinary", "constrained")
MODEL = ("basic", "extended")
NUTRIENTS = X_NAMES + ["protein", "sodium", "events"]
COV = BODY + NUTRIENTS + BEHAV + MED
MIN_FAMILIES = 100
MIN_TRAIN = 200
MIN_FRACTION = .80
COLS = ["endpoint", "source", "x", "method", "model"]
NUM = ["n", "nf", "a", "b", "ab", "sa", "sb", "sab", "joint", "total", "direct"]
SAVETO = WORK/"profiles"


def get(path):
    return json.loads(path.read_bytes())


def check_dirs():
    integrity.verify(STUDY)
    check(WORK.is_absolute() and WORK.is_dir() and not WORK.resolve().is_relative_to(STUDY.parent),
          "private work directory required")
    check(not SAVETO.is_symlink(), "output links are disallowed")
    # Authenticate the discovery choices before loading any evaluation outcomes.
    integrity.candidate_lock(WORK/"discovery/selection.json")
    return sha(Path(__file__))


def training_panel(d):
    folder = WORK/"discovery"
    f = folder/"traits.parquet"
    check(sha(f) == get(folder/"breadth.json")["sha256"], "training traits")
    y = pd.read_parquet(f).set_index(PID, verify_integrity=True)
    check(y.index.equals(d.index) and len(y.columns) == 1440 and y.columns.is_unique, "panel alignment")
    return y


def evaluation_scores(data):
    """Ordinary and constrained projections use the same people and microbial features."""
    check(data.index.is_unique and data.groupby(FAM).role.nunique().max() == 1, "family overlap")
    probe = data.role.isin(EVAL).to_numpy()
    subset = data.role.eq("discovery").to_numpy() & data[BODY+X_NAMES].notna().all(1).to_numpy()
    check(not (subset & probe).any(), "discovery leak")
    d = data.loc[probe].copy()
    tr = data.loc[subset]
    a, names = abundance(data)
    for x in X_NAMES:
        raw = project(tr, a[subset], a[probe], x)
        d[[x+"_ordinary", x+"_constrained"]] = raw[:, [0, 2]]
    return d, len(tr), len(names)


def scale_fit(raw):
    """Use discovery observations only. Mean impute AFTER clipping and standardising."""
    valid = np.isfinite(raw)
    obs = valid.any(1)
    if not obs.any():
        return None
    frac = valid[obs].mean(0)
    keep = np.flatnonzero((frac >= MIN_FRACTION) & (valid.sum(0) >= MIN_TRAIN))
    if not len(keep):
        return None
    y = np.where(valid[:, keep], raw[:, keep], np.nan)
    lo, hi = np.nanquantile(y, [.01, .99], axis=0)
    y = np.clip(y, lo, hi)
    mu, sd = np.nanmean(y, 0), np.nanstd(y, 0)
    use = sd > 1.e-11
    if not use.any():
        return None
    return keep[use], np.stack([a[use] for a in [lo, hi, mu, sd]])


def scale_apply(raw, limits):
    lo, hi, mu, sd = limits
    seen = np.isfinite(raw)
    y = np.where(seen, (np.clip(raw, lo, hi)-mu)/sd, 0.)
    return y, seen.mean(1)


def ridge_direction(v, m, c):
    """Regress the discovery OOF score on the multivariate outcome at fixed diet and C."""
    q = orthogonal(c)
    v, m = v-q@(q.T@v), m-q@(q.T@m)
    a = v.T@v
    a.flat[::len(a)+1] += len(v)
    b = solve(a, v.T@m, assume_a="pos")
    check(np.allclose(a@b, v.T@m, rtol=1.e-7, atol=1.e-8), "profile fit")
    return b


def learn(d, y, sources=SOURCES):
    check(d.role.eq("discovery").all() and y.index.equals(d.index), "discovery only")
    weights = {}
    for tag in sources:
        fields = [k for k in y if group(k) == tag]
        if not fields:
            continue
        a = y[fields].to_numpy(float)
        params = scale_fit(a)
        if params is None:
            continue
        ix, limits = params
        values, coverage = scale_apply(a[:, ix], limits)
        is_cgm = tag == "cgm"
        for x in X_NAMES:
            m = "gut_"+x
            use = (coverage >= MIN_FRACTION) & d[[x, m]].notna().all(1).to_numpy()
            if is_cgm:
                use &= d.device.notna().to_numpy()
            t = d.loc[use]
            if t[FAM].nunique() < MIN_TRAIN:
                continue
            diet, score = zscore(clipped(t[[x, m]].to_numpy(float))).T
            mix = confounders(t, np.ones(len(t), bool), is_cgm)
            c = np.column_stack([mix, t[FOLD].to_numpy(float), coverage[use], diet])
            b = ridge_direction(values[use], score, c)
            if np.linalg.norm(b) < 1.e-10 or (values[use]@b).std() < 1.e-10:
                continue
            weights[(tag, x)] = (tuple(fields[j] for j in ix), limits, b, len(t))
    return weights


def fingerprint(weights):
    # The digest records the recipe without exporting individual observations or coefficients.
    serial = [(tag, x, cols, p.tolist(), b.tolist(), n)
              for (tag, x), (cols, p, b, n) in sorted(weights.items())]
    return hashlib.sha256(json.dumps(serial, allow_nan=False, sort_keys=True).encode()).hexdigest()


def score_profile(y, spec):
    cols, limits, b, n = spec
    v, coverage = scale_apply(y[list(cols)].to_numpy(float), limits)
    return np.where(coverage >= MIN_FRACTION, v@b, np.nan), coverage


def common_rows(d):
    return (np.isfinite(d[COV].to_numpy(float)).all(1)
            & np.isfinite(d[[x+"_"+k for x in X_NAMES for k in METHOD]].to_numpy(float)).all(1))


def extra(d, x):
    cols = [k for k in NUTRIENTS+BODY if k != x]
    z = clipped(d[cols].to_numpy(float))
    z = (z-z.mean(0))/np.maximum(z.std(0), 1.e-8)
    return np.column_stack([z, d[BEHAV+MED].to_numpy(float)])


def block(t, raw, names, device, diets, coverage=None):
    """Each outcome uses one stable evaluation sample for both scores and both models."""
    g, families = pd.factorize(t[FAM])
    ng = len(families)
    if ng < MIN_FAMILIES:
        return []
    check(g.min() >= 0 and np.isfinite(raw).all(), "outcome chunk")
    keep = ((np.std(clipped(raw), 0) > 1.e-11) & (pd.DataFrame(raw).nunique().to_numpy() >= 10))
    if not keep.any():
        return []
    y = zscore(clipped(raw[:, keep]))
    names = np.asarray(names)[keep]
    c = confounders(t, np.ones(len(t), bool), device)
    if coverage is not None:
        c = np.column_stack([c, coverage])
    base = orthogonal(c)
    rows = []
    for x in diets:
        cols = [x+"_"+k for k in METHOD]
        v = zscore(clipped(t[[x, *cols]].to_numpy(float)))
        rich = orthogonal(np.column_stack([c, extra(t, x)]))
        for cov, q in zip(MODEL, (base, rich), strict=True):
            if ng <= q.shape[1]+3:
                continue
            allowed = np.array([cov != "extended" or group(name) != "anth" for name in names])
            # Exclude outcomes already spanned by the adjustment set, including body measures.
            mtx = orthogonal(np.column_stack([q, v[:, 0]]))
            allowed &= np.linalg.norm(y-mtx@(mtx.T@y), axis=0) > 1.e-7
            if not allowed.any():
                continue
            for j, method in enumerate(METHOD):
                r = many(q, v[:, 0], v[:, 1+j], y[:, allowed], g)
                check(np.allclose(r["total"]-r["direct"], r["ab"], atol=1.e-10), "identity")
                for i, name in enumerate(names[allowed]):
                    tag = group(name)
                    z = (name, tag, x, method, cov, len(t), ng, r["a"], r["b"][i], r["ab"][i],
                         r["sa"], r["sb"][i], r["sab"][i], r["joint"][i], r["total"][i], r["direct"][i])
                    rows.append(z)
    return rows

def evaluate(d, y, weights):
    check(d.index.equals(y.index), "held-out alignment")
    valid = common_rows(d)
    single, multi = [], []
    for device, mask, fields in matrices(d, y):
        use = mask & valid
        if use.sum() < MIN_FAMILIES:
            continue
        single.extend(block(d.loc[use], y.loc[use, fields].to_numpy(float), fields, device, X_NAMES))
    for (tag, x), fit in weights.items():
        v, frac = score_profile(y, fit)
        use = valid & np.isfinite(v)
        if tag == "cgm":
            use &= d.device.notna().to_numpy()
        multi.extend(block(d.loc[use], v[use, None], [tag+":profile"], tag == "cgm", [x], frac[use]))
    return tuple(pd.DataFrame(r, columns=COLS+NUM) for r in [single, multi])


def hypotheses(names):
    return pd.DataFrame(((name, group(name), x, m, model)
                         for name in names for x in X_NAMES for m in METHOD for model in MODEL), columns=COLS)


def combine(names, r, o, profile=False):
    """A strict two-group test and an explicitly separate inverse-variance screen.

    Keep every slot, including unavailable outcome groups. Apply Holm within each of four
    families and use a further factor of four for statements spanning the experiment.
    """
    result = hypotheses(names)
    for suf, data in (("r", r), ("o", o)):
        check(set(data.endpoint) <= set(names), "endpoint outside panel")
        result = result.merge(data.rename(columns={c:c+"_"+suf for c in NUM}), on=COLS,
                              how="left", validate="one_to_one")
    ok = result[["joint_r", "joint_o"]].notna().all(1)
    same = (result.a_r > 0) & (result.a_o > 0) & (result.b_r*result.b_o > 0)
    if profile:
        same &= result.b_r > 0
    result["available"] = ok
    match = ok & same
    result["rep"] = np.where(match, np.maximum(result.joint_r, result.joint_o), 1.)
    for k in ["a", "b"]:
        er = np.maximum(result["s"+k+"_r"].to_numpy(float), 1.e-10)
        eo = np.maximum(result["s"+k+"_o"].to_numpy(float), 1.e-10)
        wr, wo = er**-2, eo**-2
        val = (result[k+"_r"]*wr+result[k+"_o"]*wo)/(wr+wo)
        result[k+"_meta"] = val
        result["p"+k+"_meta"] = 2*norm.sf(np.abs(val)*np.sqrt(wr+wo))
    result["meta"] = np.where(match, np.maximum(result.pa_meta, result.pb_meta), 1.)
    for col in ("meta","rep"):
        result[col+"_holm"] = adjusted(result[col])
        result[col+"_all"] = np.minimum(1., 4.*result[col+"_holm"])
    result["min_product"] = np.where(match, np.minimum(abs(result.ab_r), abs(result.ab_o)), 0.)
    check(len(result) == 12*len(names) and not result.duplicated(COLS).any(), "screen slots")
    check((result.loc[~match, ["rep","meta"]] == 1.).all().all(), "failed slot")
    return result


def display(r, label):
    print("SCOPE", label, len(r), "available", int(r.available.sum()))
    for (k, m), g in r.groupby(["method","model"]):
        rep, meta = [g[g[key+"_all"] < .05] for key in ("rep","meta")]
        print(k, m, "both", len(rep), "combined", len(meta), "families", rep.source.value_counts().to_dict())
        t = g[g.min_product.gt(0)].sort_values(["rep","meta"]).drop_duplicates("source")
        for z in t.head(5).itertuples():
            print("%s %-42s %d/%d %+.5f %+.5f rep%.3g meta%.3g" % (
                z.x, z.endpoint[:43], z.n_r, z.n_o, z.ab_r, z.ab_o, z.rep_all, z.meta_all))


def verify():
    s = get(SAVETO/"checks.json")
    check(s["code"] == check_dirs() and s["base"] == integrity.verify(STUDY), "source version")
    for name, n in [("individual", 1440), ("domains", len(SOURCES))]:
        p = SAVETO/(name+".parquet")
        check(sha(p) == s[name], "saved panel")
        r = pd.read_parquet(p)
        check(len(r) == n*12 and not r.duplicated(COLS).any(), "denominators")
        for suf in ("r","o"):
            q = r.loc[r.available]
            check(np.allclose(q["a_"+suf]*q["b_"+suf], q["ab_"+suf]), "products")
            check(np.allclose(q["total_"+suf]-q["direct_"+suf], q["ab_"+suf]), "paths")
            for groupname in ["method", "model"]:
                same = q.groupby([k for k in COLS if k != groupname])["n_"+suf].nunique()
                check(same.max() == 1, "same samples")
        for key in ["rep", "meta"]:
            check(np.allclose(r[key+"_all"], np.minimum(1., 4*adjusted(r[key]))), "correction")
        display(r, name)
    print("PROFILES VERIFIED", sha(SAVETO/"checks.json"))


def run():
    code = check_dirs()
    check(not SAVETO.exists(), "workspace already in use")
    data = joined()
    tr = data.loc[data.role.eq("discovery")]
    y = training_panel(tr)
    weights = learn(tr, y)
    check(weights and set(y.columns) and {group(k) for k in y} <= set(SOURCES), "sources")
    names = sorted(y.columns)
    receipt = {"base": integrity.verify(STUDY), "code": code, "recipe": fingerprint(weights),
               "composition": {tag+"_"+x: [len(v[0]), v[-1]] for (tag,x),v in weights.items()}}
    print("DISCOVERY FIT", len(weights), receipt["recipe"], flush=True)
    held, count, taxa = evaluation_scores(data)
    receipt.update(n_train=count, taxa=taxa)
    print("SCORE TRAINING", count, "taxa", taxa, flush=True)
    fits = []
    for role in EVAL:
        d = held.loc[held.role.eq(role)]
        yy = assemble(d, names)
        fits.append(evaluate(d, yy, weights))
        print(role, "tested", [len(k) for k in fits[-1]], flush=True)
    output = {"individual": combine(names, fits[0][0], fits[1][0]),
              "domains": combine([tag+":profile" for tag in SOURCES], fits[0][1], fits[1][1], profile=True)}
    SAVETO.mkdir(mode=0o700)
    for k, frame in output.items():
        path = SAVETO/(k+".parquet")
        frame.to_parquet(path, index=False)
        receipt[k] = sha(path)
    write(SAVETO/"checks.json", receipt)
    verify()


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="Validate a private completed run")
    if p.parse_args().check:
        verify()
    else:
        run()
