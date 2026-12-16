"""Outcome-free microbiome scores fitted on development families only."""
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve

from features import ALCOHOL, SMOKE, load
from inventory import DISC, FAM, PID, ROLE, STUDY, WORK, check, sha, write

X_NAMES = ["fiber", "upf", "carb"]
SITES = ["gut", "oral"]
FIT = WORK / "projection"
EPS = 1.e-6


def continuous(d):
    age = (d.age_calendar_years.to_numpy(float) - 50.) / 10.
    sex = d.sex_code.to_numpy(float)
    yr = ((d["first"] - pd.Timestamp("2019-01-01")).dt.days / 365.25).to_numpy()
    return np.column_stack([np.ones(len(d)), age, age**2, sex, sex*age, np.log(d.kcal.to_numpy(float)),
                            np.log(d.days.to_numpy(float)), yr, np.sin(yr*2*np.pi), np.cos(yr*2*np.pi)])


def categories(d, train, cols):
    """Reference = modal training category. Unseen levels project to that reference."""
    terms = []
    for k in cols:
        s = d[k].astype("string").fillna("__MISSING__").replace("", "__MISSING__")
        levels = s.loc[train].value_counts()
        for cat in levels.index[1:]:
            terms.append(s.eq(cat).to_numpy(float))
    return np.column_stack(terms) if terms else np.empty((len(d), 0))


def confounders(d, train, device=False):
    return np.column_stack([continuous(d), categories(d, train, [SMOKE, ALCOHOL] + (["device"] if device else []))])


def limits(x, train):
    return np.quantile(x[train], [.01, .99], axis=0)


def clr(ab, sel, eps=EPS):
    z = np.log(ab[:, sel] + eps)
    return z - z.mean(axis=1, keepdims=True)


def residual(c, z):
    return z - c @ (np.linalg.pinv(c, rcond=1.e-10) @ z)


def train_score(ab, x, c, *, penalty=1., eps=EPS, support=.10):
    """Fit one X. No outcome argument. Coefficients are on CLR scale."""
    sel = np.flatnonzero(np.mean(ab > 0, axis=0) >= support)
    check(len(sel) > 5, "insufficient taxa")
    z = clr(ab, sel, eps)
    s = z.std(axis=0)
    check(np.min(s) > 1e-9, "degenerate taxonomy")
    z = z / s
    lo, hi = np.quantile(x, [.01, .99])
    q = np.clip(x, lo, hi)
    q = (q - q.mean()) / q.std()
    a = residual(c, z)
    b = residual(c, q)
    gram = a.T @ a
    gram.flat[::len(gram)+1] += len(a) * penalty
    coef = solve(gram, a.T @ b, assume_a="pos") / s
    coef -= coef.mean()
    fitted = clr(ab, sel, eps) @ coef
    scale = fitted.std()
    check(np.isfinite(scale) and scale > 1.e-9, "degenerate score")
    return dict(sel=sel, coef=coef, mu=fitted.mean(), sd=scale, eps=eps,
                x_limits=np.asarray([lo, hi]), n_train=len(x), ridge=penalty)


def apply_score(ab, pars):
    return (clr(ab, pars["sel"], pars["eps"]) @ pars["coef"] - pars["mu"]) / pars["sd"]


def fit_scores(d, ab, site, exposure, target, save=True, **opts):
    y = d[exposure].to_numpy(float)
    use = d.eligible.to_numpy() & np.isfinite(y) & d[site + "_observed"].to_numpy(bool)
    is_disc = d[ROLE].eq(DISC).to_numpy()
    fold = d.cv_fold.fillna(-1).to_numpy(int)
    out = np.full(len(d), np.nan)
    audit = []
    for j in [0, 1, 2, 3, 4, -1]:
        tr = use & is_disc & (fold != j)
        te = use & (fold == j)
        check(not set(d.loc[tr, FAM]) & set(d.loc[te, FAM]), "family leakage")
        check((is_disc[te].all() if j >= 0 else not is_disc[te].any()), "score role")
        c = confounders(d.loc[tr], np.ones(tr.sum(), dtype=bool))
        pars = train_score(ab[tr], y[tr], c, **opts)
        out[te] = apply_score(ab[te], pars)
        if save:
            np.savez(FIT / f"{target}_{j}.npz", **pars)
        audit.append([int(j), int(tr.sum()), int(te.sum()), len(pars["sel"])])
    check(np.array_equal(use, np.isfinite(out)), "incomplete OOF score")
    return out, audit


def main():
    start = time.monotonic()
    FIT.mkdir(exist_ok=True, parents=True)
    d = load()
    out = d[[PID, ROLE, FAM, "cv_fold"]].copy()
    audits = {}
    for site in SITES:
        with load(site + ".npz") as f:
            check(np.array_equal(f["pid"], d[PID]), "profile index")
            ab = f["ab"]
            taxa = f["taxa"]
        for x in X_NAMES:
            tag = site + "_" + x
            v, audits[tag] = fit_scores(d, ab, site, x, tag)
            out[tag] = v
            use = d[ROLE].eq(DISC).to_numpy() & np.isfinite(v)
            t = d.loc[use]
            c = confounders(t, np.ones(len(t), dtype=bool))
            a = residual(c, t[x].to_numpy(float))
            b = residual(c, v[use])
            print(tag, "development OOF", int(use.sum()), "partial r", round(np.corrcoef(a, b)[0, 1], 4),
                  "full fit", audits[tag][-1], flush=True)
            with np.load(FIT / f"{tag}_-1.npz", allow_pickle=False) as f:
                i = f["sel"]
                logab = clr(ab[use], i)
                beta = f["coef"]
                important = np.argsort(-np.abs(beta * logab.std(0)))[:20]
                audits[tag+"_terms"] = [[str(taxa[i[k]]), float(beta[k]), float(logab[:, k].std())] for k in important]
    out.to_parquet(FIT / "scores.parquet", index=False)
    write(FIT / "receipt.json", dict(fits=audits, seconds=time.monotonic()-start,
          code=sha(STUDY / "scores.py"), assets={p.name: sha(p) for p in FIT.iterdir()
                                                if p.suffix in [".npz", ".parquet"]}))
    print("PROJECTION COMPLETE", int(time.monotonic()-start))


def scored():
    d = load()
    p = FIT / "scores.parquet"
    check(sha(p) == json.loads((FIT / "receipt.json").read_bytes())["assets"][p.name],
          "score hash")
    scores = pd.read_parquet(p)
    cols = [PID, ROLE, FAM, "cv_fold"]
    check(d[cols].equals(scores[cols]), "household or score alignment")
    return d.join(scores.drop(columns=cols))


if __name__ == "__main__":
    main()
