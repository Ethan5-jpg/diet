"""Can diet-trained scores be separated from anthropometry in the training families?"""
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve

from inventory import FAM, STUDY, check, sha, write
from layers import EXTRA, joined, subset
from paths import adjusted, bootstrap, clipped, design, many, zscore
from prediction import DEVICE
from scores import apply_score, clr, confounders, residual, train_score
from transfer import abundance

XS = ["fiber", "upf"]
BODY = ["bmi", "height", "waist"]
YS = ["bmi", "waist", "fatmass", "ratio", "meanCGM", "mag", "tag492"]
METHODS = ["same", "conditional", "constrained"]
ROLES = ["reserved", "outside"]


def project(t, a, test, x):
    check(t.role.eq("discovery").all() and len(t) == len(a), "training data")
    c = confounders(t, np.ones(len(t), bool))
    b = residual(c, zscore(clipped(t[BODY].to_numpy(float))))
    y = t[x].to_numpy(float)
    u = clipped(y)
    f = residual(c, (u-u.mean())/u.std())
    original = train_score(a, y, c)
    control = train_score(a, y, np.column_stack([c, b]))
    out = [apply_score(test, p) for p in [original, control]]
    idx = original["sel"]
    z = clr(a, idx)
    scale = z.std(0)
    z = residual(c, z/scale)
    gram = z.T@z
    gram.flat[::len(gram)+1] += len(z)
    cross = z.T@b/len(z)
    reg = solve(gram, np.column_stack([z.T@f, cross]), assume_a="pos")
    usual, aux = reg[:, 0], reg[:, 1:]
    multiplier = np.linalg.pinv(cross.T@aux, hermitian=True, rcond=1.e-10)@(cross.T@usual)
    weight = usual-aux@multiplier
    check(np.max(np.abs(cross.T@weight)) < 1.e-8, "body constraint")
    check(np.allclose(gram@weight+cross@multiplier, z.T@f, atol=1.e-7), "stationarity")
    check(np.allclose(usual/scale-(usual/scale).mean(), original["coef"], atol=1.e-9), "replay ridge")
    u = clr(a, idx)@(weight/scale)
    v = clr(test, idx)@(weight/scale)
    out.append((v-u.mean())/u.std())
    scores = np.column_stack(out)
    check(np.isfinite(scores).all(), "projection")
    return scores


def augment(d, a):
    check(d.groupby(FAM).role.nunique().max() == 1, "families overlap")
    tr = d.role.eq("discovery").to_numpy() & d[BODY+XS].notna().all(1).to_numpy()
    te = d.role.isin(ROLES).to_numpy()
    check(not (tr & te).any(), "role leak")
    out = d.loc[te].copy()
    out["ratio"] = np.log(out.fatmass.where(out.fatmass > 0)/out.lean.where(out.lean > 0))
    out["ratio"] = out.ratio.where(out.base_lean_date.eq(out.base_fatmass_date) &
                                    np.isclose(out.base_fatmass, out.fatmass, rtol=1.e-5))
    for x in XS:
        out[[x+"_"+name for name in METHODS]] = project(d.loc[tr], a[tr], a[te], x)
    return out, int(tr.sum())


def fit(d, x, y, seed, draws):
    cols = [x+"_"+k for k in METHODS]
    t = d.dropna(subset=[x, y, *cols]+(["device"] if y in DEVICE else []))
    check(t[FAM].nunique() >= 100, "role support")
    estimates, b = {}, {}
    for k, col in zip(METHODS, cols, strict=True):
        u, q, v, g, _ = design(t, x, col, y, device=y in DEVICE)
        check(u.index.equals(t.index), "different subjects")
        r = many(q, *v.T, g)
        b[k] = bootstrap(q, v, g, draws, seed)["ab"][:, 0]
        estimates[k] = dict(n=len(u), families=int(g.max()+1), a=float(r["a"]), b=float(r["b"][0]),
                            ab=float(r["ab"][0]), joint=float(r["joint"][0]),
                            ci=np.quantile(b[k], [.025, .975]).tolist())
    contrast = b["constrained"]-b["same"]
    cut = .025/(len(XS)*len(YS))
    z = dict(value=estimates["constrained"]["ab"]-estimates["same"]["ab"],
             interval=np.quantile(contrast, [.025, .975]).tolist(),
             simultaneous=np.quantile(contrast, [cut, 1-cut]).tolist())
    return estimates, z


def correct(results):
    keys = list(results["reserved"]["estimates"])
    check(len(keys) == 42 and set(keys) == set(results["outside"]["estimates"]), "full comparison set")
    for role in ROLES:
        z = results[role]["estimates"]
        q = adjusted([z[k]["joint"] for k in keys])
        for key, v in zip(keys, q, strict=True):
            z[key]["holm"] = float(v)
    common = []
    for name in keys:
        r, o = [results[k]["estimates"][name] for k in ROLES]
        ok = all(r[v]*o[v] > 0 for v in ["a", "b"])
        common.append(max(r["joint"], o["joint"]) if ok else 1.)
    return dict(zip(keys, adjusted(common).tolist(), strict=True))


def main():
    start = time.monotonic()
    dest = EXTRA/"body_score.json"
    check(not dest.exists(), "body score already assessed")
    data = joined().dropna(subset=["gut_fiber", "gut_upf", *XS])
    d, n = augment(data, abundance(data)[0])
    print("discovery", n)
    draws = 4999
    results = {}
    for j, role in enumerate(ROLES):
        t, _ = subset(d, role)
        estimates, shifts, corr = {}, {}, {}
        for i, x in enumerate(XS):
            cols = ["gut_"+x]+[x+"_"+k for k in METHODS]
            corr[x] = t[cols].corr().to_numpy().tolist()
            for l, y in enumerate(YS):
                z, h = fit(t, x, y, 560123+100*j+10*i+l, draws)
                stem = x+"_"+y
                estimates.update({stem+"_"+k: r for k, r in z.items()})
                shifts[stem] = h
                print("%s %-15s %d a %+.4f %+.4f %+.4f ab %+.4f %+.4f %+.4f shift %+.4f [%+.4f,%+.4f]" % (
                    role[0], stem, z["same"]["n"], *[z[k]["a"] for k in METHODS],
                    *[z[k]["ab"] for k in METHODS], h["value"], *h["simultaneous"]), flush=True)
        results[role] = dict(estimates=estimates, shifts=shifts, correlation=corr)
    common = correct(results)
    for k in METHODS:
        print(k, [(name.removesuffix("_"+k), round(v, 5)) for name, v in common.items()
                  if v < .05 and name.endswith("_"+k)])
    write(dest, dict(results=results, common=common, draws=draws, training=n, elapsed=time.monotonic()-start,
                     code=sha(STUDY/"body_score.py")))
    print("BODY SCORE COMPLETE", round(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
