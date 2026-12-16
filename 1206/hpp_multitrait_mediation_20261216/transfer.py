"""Can weights learned only from dietary *changes* recover the visit-level phenotype pattern?"""
import json
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve

from features import load
from inventory import (D, FAM, KEY, PID, PROJECT, STUDY, W20, check, read, samples, sha, shared, write)
from layers import EXTRA, joined, subset
from longitudinal import SHIFT, differences
from paths import adjusted, bootstrap, clipped, design, family_test, many
from phenotypes import AWAY
from prediction import DEVICE
from scores import FIT, apply_score, clr, confounders, residual

DIETS = {"fiber": ["fatmass", "vat", "bmi", "waist", "sos", "meanCGM"],
         "upf": ["tag492", "sleepHR", "mag", "meanCGM", "fatmass", "vat"]}
METHODS = ["original", "baseline", "change"]
ROLES = ["holdouts", "reserved", "outside"]


def abundance(d):
    with load("gut.npz") as f:
        ix = pd.Index(f["pid"]).get_indexer(d.index)
        check((ix >= 0).all(), "persons")
        taxa = f["taxa"].tolist()
        a = f["ab"][ix]
    check(taxa == json.loads((D/"gut_taxa.json").read_bytes()), "feature order")
    check(np.isfinite(a).all() and (a >= 0).all() and np.allclose(a.sum(1), 1), "baseline gut profiles")
    return a, taxa


def second(d, taxa):
    people = d[KEY].reset_index(drop=True).copy()
    people["research_stage"] = AWAY
    reg = samples(people)
    keys = KEY+["sample_id"]
    s = reg.loc[reg.site.eq("gut"), [*keys, "mdate"]]
    p = shared("gut_selected_abundance")
    receipt = PROJECT/f"data_qc/{W20}/access_receipts/005.json"
    check(json.loads(receipt.read_bytes())["source_sha256"] == sha(p), "source file")
    t = read(p, keys+["site"]+taxa, people)
    z = s.merge(t, on=keys, validate="one_to_one").set_index(PID).reindex(d.index)
    check(z.site.eq("gut").all() and z.mdate.eq(d.r_gut_date).all(), "second visit dates")
    a = z[taxa].to_numpy(float)
    check(np.isfinite(a).all() and (a >= 0).all() and np.allclose(a.sum(1), 1, atol=.001, rtol=0), "gut profiles")
    return a/a.sum(1, keepdims=True)


def ridge_weights(z, x, c):
    """Fit standardized diet from a CLR matrix or its paired difference, with lambda = n."""
    s = z.std(0)
    check(s.min() > 1.e-9, "training matrix variation")
    r = residual(c, z/s)
    u = clipped(x)
    f = residual(c, (u-u.mean())/u.std())
    gram = r.T @ r
    gram.flat[::len(gram)+1] += len(z)
    w = solve(gram, r.T @ f, assume_a="pos")/s
    return w-w.mean()


def learn(t, base, later, x):
    check(t.role.eq("discovery").all() and t.r_ordered.all(), "training data")
    sel = np.flatnonzero(np.mean(base > 0, axis=0) >= .10)
    check(len(sel) > 5 and len(t) == len(base) == len(later), "training support")
    z = clr(base, sel)
    delta = clr(later, sel)-z
    c = confounders(t, np.ones(len(t), bool))
    plus = np.column_stack([c, clipped(t[SHIFT].to_numpy(float))])
    w = ridge_weights(z, t[x].to_numpy(float), c)
    v = ridge_weights(delta, t["d_"+x].to_numpy(float), plus)
    return sel, w, v


def frozen(d, a, b):
    check(d[FAM].notna().all() and d.index.is_unique and d.groupby(FAM).role.nunique().max() == 1, "roles")
    tr = (d.r_ordered & d.role.eq("discovery")).to_numpy()
    te = d.role.ne("discovery").to_numpy()
    check(not set(d.loc[tr, FAM]) & set(d.loc[te, FAM]), "training and evaluation overlap")
    t = differences(d.loc[tr])
    check(len(t) == tr.sum() and t.index.equals(d.index[tr]), "training order")
    out = d.loc[te].copy()
    paired = out.r_ordered.to_numpy()
    check(np.isfinite(b).all(1).tolist() == d.r_ordered.tolist(), "paired data")
    receipt = json.loads((FIT/"receipt.json").read_bytes())["assets"]
    meta = dict(n=len(t), families=int(t[FAM].nunique()))
    for x in DIETS:
        p = FIT/f"gut_{x}_-1.npz"
        check(sha(p) == receipt[p.name], "baseline projection")
        col = "gut_"+x
        with np.load(p, allow_pickle=False) as f:
            check(np.allclose(out[col], apply_score(a[te], f)), "visit 1 replay")
            check(np.allclose(out.loc[paired, "r_"+col], apply_score(b[te][paired], f)), "visit 2 replay")
        sel, w, v = learn(t, a[tr], b[tr], x)
        base, later = clr(a[te], sel), clr(b[te][paired], sel)
        out[x+"_original"] = out[col]
        out.loc[paired, x+"_original_delta"] = out.loc[paired, "r_"+col]-out.loc[paired, col]
        for k, u in (("baseline", w), ("change", v)):
            out[x+"_"+k] = base @ u
            out.loc[paired, x+"_"+k+"_delta"] = (later-base[paired]) @ u
        fields = [x+"_"+k for k in METHODS]
        meta[x] = dict(features=len(sel), weight_cosine=float(w@v/np.linalg.norm(w)/np.linalg.norm(v)),
                       test_correlations=out[fields].corr().to_numpy().tolist())
    return out, meta


def estimate(t, x, y, extra, seed, draws):
    move = y == "delta"
    label = "d_"+x if move else x
    keys = [x+"_"+k+("_delta" if move else "") for k in METHODS]
    endpoints = [] if move else [y]
    present = [label, *keys, *endpoints, *extra]+(["device"] if y in DEVICE else [])
    t = t.dropna(subset=present)
    r = dict(n=len(t), families=int(t[FAM].nunique()))
    if r["families"] < 100:
        return r
    boot = {}
    for k, m in zip(METHODS, keys, strict=True):
        _, q, v, g, _ = design(t, label, m, endpoints, device=y in DEVICE, extra=extra)
        if move:
            xx, mm = (v-q@(q.T@v)).T
            a = float(xx@mm/(xx@xx))
            p = family_test(a, (xx*(mm-a*xx)/(xx@xx))[:, None], g, r["families"], q.shape[1]+1)[0][0]
            result = dict(a=a, value=a, p=float(p))
        else:
            z = many(q, *v.T, g)
            result = dict(a=float(z["a"]), b=float(z["b"][0]), value=float(z["ab"][0]), p=float(z["joint"][0]))
        # Identical ordered rows and seeds for all methods within a comparison.
        boot[k] = bootstrap(q, v, g, draws, seed)["a" if move else "ab"][:, 0]
        result["ci"] = np.quantile(boot[k], [.025, .975]).tolist()
        r[k] = result
    for ref in ["original", "baseline"]:
        r["vs_"+ref] = dict(diff=r["change"]["value"]-r[ref]["value"],
                            ci=np.quantile(boot["change"]-boot[ref], [.025, .975]).tolist())
    return r


def main():
    start = time.monotonic()
    dest = EXTRA/"transfer.json"
    check(not dest.exists(), "results present")
    data = joined().dropna(subset=["gut_fiber", "gut_upf"])
    a, taxa = abundance(data)
    b = np.full_like(a, np.nan)
    b[data.r_ordered] = second(data.loc[data.r_ordered], taxa)
    test, meta = frozen(data, a, b)
    print("TRAIN", meta, flush=True)
    results = {}
    for j, role in enumerate(ROLES):
        t, extra = subset(test, role)
        r = differences(t)
        rows = {}
        for i, (x, endpoints) in enumerate(DIETS.items()):
            seed = 20459216+100*j+20*i
            rows[x] = {"delta": estimate(r, x, "delta", [*extra, *SHIFT], seed, 4999)}
            for k, y in enumerate(endpoints):
                rows[x][y] = estimate(t, x, y, extra, seed+k+1, 2499 if not j else 999)
        for move in [True, False]:
            tests = [(x, y, z, m) for x, u in rows.items() for y, z in u.items()
                     if (y == "delta") == move for m in METHODS]
            q = adjusted([z.get(m, {}).get("p", 1.) for x, y, z, m in tests])
            for (x, y, z, m), p in zip(tests, q, strict=True):
                if m in z:
                    z[m]["holm"] = float(p)
        for x, u in rows.items():
            for y, z in u.items():
                if "change" in z:
                    k = z["change"]
                    print("%s %s %-8s n%d original %+.4f baseline %+.4f change %+.4f [%+.4f,%+.4f] H%.3g" % (
                        role, x, y, z["n"], *[z[m]["value"] for m in METHODS], *k["ci"], k["holm"]), flush=True)
        results[role] = rows
    write(dest, dict(training=meta, results=results, seconds=time.monotonic()-start, code=sha(STUDY/"transfer.py")))
    print("TRANSFER COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
