"""Post-hoc atlas. Preserve the full, locked discovery denominator for every comparison."""
import json
import time

import numpy as np
import pandas as pd

from breadth import assemble
from inventory import FAM, PID, STUDY, WORK, check, sha, write
from layers import BEHAV, EXTRA, MED, joined
from paths import adjusted, clipped, many, orthogonal, zscore
from phenotypes import PANEL
from scores import X_NAMES, confounders
from screen import hypotheses, matrices

ROOT = EXTRA/"atlas"
KEYS = ["x", "m", "y"]
STATS = ["n", "families", "a", "b", "ab", "total", "joint"]


def audit(d, y):
    check(d.index.equals(y.index), "cohort order")
    need = [*X_NAMES, "events", "protein", "sodium"]
    valid = d[[*need, *BEHAV, *MED]].notna().all(axis=1).to_numpy()
    fam = d[FAM].to_numpy()
    values = {k: d[k].to_numpy(float) for pair in hypotheses() for k in pair}
    rows = []
    observed = d[[*BEHAV, *MED]].to_numpy(float)
    for i, (device, base, names) in enumerate(matrices(d, y)):
        cases = {}
        block = y[names].to_numpy(float)
        for x, m in hypotheses():
            v, u = values[x], values[m]
            target = base & np.isfinite(v) & np.isfinite(u)
            for model in ["main", "expanded"]:
                use = target if model == "main" else target & valid
                if use.sum() < 200:
                    continue
                key = np.packbits(use).tobytes()
                if key not in cases:
                    g, fams = pd.factorize(fam[use])
                    cases[key] = None
                    if len(fams) >= 200:
                        c = confounders(d.loc[use], np.ones(len(g), dtype=bool), device)
                        w = clipped(block[use])
                        eligible = (w.std(0) > 1.e-11) & (pd.DataFrame(block[use]).nunique().to_numpy() >= 10)
                        if eligible.any():
                            cases[key] = (len(fams), g, c, {"main": orthogonal(c)}, zscore(w[:, eligible]),
                                          np.asarray(names)[eligible])
                z = cases[key]
                if z is None:
                    continue
                nf, g, c, cov, ys, labs = z
                if model == "expanded" and x not in cov:
                    e = clipped(d.loc[use, [k for k in need if k != x]].to_numpy(float))
                    e = (e-e.mean(0))/np.maximum(e.std(0), 1.e-8)
                    cov[x] = orthogonal(np.column_stack([c, e, observed[use]]))
                q = cov["main" if model == "main" else x]
                result = many(q, zscore(clipped(v[use])), zscore(clipped(u[use])), ys, g)
                for j, lab in enumerate(labs):
                    rows.append((x, m, lab, model, len(g), nf, result["a"], result["b"][j],
                                 result["ab"][j], result["total"][j], result["joint"][j]))
        if i % 100 == 0:
            print("mask", i, len(rows), flush=True)
    return pd.DataFrame(rows, columns=[*KEYS, "model", *STATS])


def datasets(data, prior):
    saved = {}
    for role in ["discovery", "reserved", "outside"]:
        d = data.loc[data.role.eq(role)]
        folder = WORK/role
        path = ROOT/(role+".parquet")
        receipt = ROOT/(role+".json")
        if receipt.exists():
            ref = json.loads(receipt.read_bytes())
            check(sha(path) == ref["digest"] and sha(STUDY/"atlas.py") == ref["code"], "cache differs")
            h = pd.read_parquet(path)
        else:
            if role == "discovery":
                p = folder/"traits.parquet"
                check(sha(p) == json.loads((folder/"breadth.json").read_bytes())["sha256"], "traits")
                y = pd.read_parquet(p).set_index(PID)
            else:
                y = assemble(d, sorted(prior.y.unique()))
            h = audit(d, y)
            h.to_parquet(path, index=False)
            write(receipt, dict(digest=sha(path), code=sha(STUDY/"atlas.py")))
        h = h.set_index([*KEYS, "model"], verify_integrity=True)
        baseline = h.xs("main", level="model")
        if role == "discovery":
            comp = prior.set_index(KEYS)
            check(len(baseline) == len(comp) and np.allclose(baseline.loc[comp.index, STATS], comp[STATS],
                  rtol=1.e-6, atol=1.e-12), "discovery replay")
        else:
            ref = json.loads((folder/"replication.json").read_bytes())
            fixed = [("fiber", "gut_fiber", y, ref["visit"][y]) for y in PANEL]
            sel = [(row["x"], row["m"], row["y"], row) for row in ref["selected"]]
            for x, m, y, z in fixed+sel:
                if z["families"] >= 200:
                    check(np.allclose(baseline.loc[(x, m, y), STATS].to_numpy(float), [z[k] for k in STATS],
                                      rtol=1.e-6, atol=1.e-12), "held replay: "+y)
        print("replayed", role, len(h), flush=True)
        saved[role] = h.add_suffix("_"+role[0])
    return saved


def combine(prior, roles):
    rows = pd.concat([prior[KEYS+["source"]].assign(model=kind) for kind in ["main", "expanded"]])
    r = rows.set_index([*KEYS, "model"], verify_integrity=True)
    for role in roles:
        r = r.join(roles[role], validate="one_to_one")
    r = r.reset_index()
    def consistent(k):
        return (r[k+"_d"]*r[k+"_r"] > 0) & (r[k+"_d"]*r[k+"_o"] > 0)
    r["complete"] = r[["joint_d", "joint_r", "joint_o"]].notna().all(axis=1)
    match = consistent("a") & consistent("b") & r.complete
    r["common"] = np.where(match, np.maximum(r.joint_r, r.joint_o), 1.)
    r["holm"] = adjusted(r.common)
    r["bh"] = adjusted(r.common, "bh")
    minimum = r[["ab_d", "ab_r", "ab_o"]].abs().min(axis=1)
    r["weakest"] = minimum.where(match, 0.).where(r.complete)
    r["rank"] = r.groupby(["x", "m", "model"]).weakest.rank(ascending=False, method="min")
    return r


def report(r):
    result = {}
    for model in ["main", "expanded"]:
        a = r[r.model.eq(model)]
        support = a[a.holm.lt(.05)]
        n = int(a.complete.sum())
        print(model, "assessed", n, "Holm", len(support), support.y.nunique(), "BH", int((a.bh < .05).sum()))
        print(support.groupby(["x", "m"]).size().to_dict())
        fields = ["x", "m", "y", "ab_d", "ab_r", "ab_o", "common", "holm", "weakest", "rank"]
        best = a.loc[a.complete & a.source.ne("blood_prior") & a.weakest.gt(0)].sort_values(
            ["weakest", "common"], ascending=[False, True]).drop_duplicates("source")
        print(best[fields].round(5).head(10).to_string(index=False))
        result[model] = dict(available=n, supported=len(support), bh=int((a.bh < .05).sum()),
                             supported_traits=int(support.y.nunique()), by_source=support.groupby("source").size().to_dict(),
                             top=best[fields].to_dict("records"))
    return result


def main():
    start = time.monotonic()
    ROOT.mkdir(exist_ok=True)
    dest = ROOT/"atlas.json"
    check(not dest.exists(), "atlas already complete")
    p = WORK/"discovery"/"screen.parquet"
    check(sha(p) == json.loads((p.parent/"selection.json").read_bytes())["sha256"], "screen lock")
    prior = pd.read_parquet(p)
    check(len(prior) == 21600 and prior.y.nunique() == 1440, "discovery universe")
    roles = datasets(joined(), prior)
    r = combine(prior, roles)
    check(len(r) == 2*len(prior), "shrinking denominator")
    out = report(r)
    p = ROOT/"atlas.parquet"
    r.to_parquet(p, index=False)
    write(dest, dict(summary=out, tests=len(r), seconds=time.monotonic()-start, digest=sha(p),
                     code=sha(STUDY/"atlas.py")))
    print("ATLAS COMPLETE", int(time.monotonic()-start), sha(dest))


if __name__ == "__main__":
    main()
