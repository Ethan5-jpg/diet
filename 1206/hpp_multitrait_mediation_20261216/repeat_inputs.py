"""Project baseline dietary scores at the second visit without retraining on that visit."""
import json
import time

import numpy as np
import pandas as pd

from features import FOOD, load, panel_indices
from inventory import (D, DAY, DISC, FAM, KEY, PID, PROJECT, ROLE, STUDY, W20,
                       WORK, check, date, read, samples, sha, shared, write)
from phenotypes import AWAY
from scores import FIT, apply_score, scored

DEST = WORK / "repeat"


def second_diet(d):
    cols = DAY + ["fiber_eligible", "energy_eligible", "energy_kcal", "fiber_g", "UPF_lower_pp", "UPF_upper_pp"]
    b = read(FOOD, cols, d).merge(d[KEY], on=KEY, validate="many_to_one")
    b["date"] = date(b.date)
    check(b.energy_eligible.all() and b.energy_kcal.between(500, 4000).all() and not b.duplicated(DAY).any(),
          "wave 2 energy and dates")
    t = b[b.fiber_eligible].copy()
    t["fiber"] = t.fiber_g * 1000/t.energy_kcal
    check(t.fiber.ge(0).all(), "second fiber")
    h = t.groupby(PID).agg(first=("date", "min"), last=("date", "max"), days=("date", "size"),
                           fiber=("fiber", "mean"), upf=("UPF_lower_pp", "mean"), upf_high=("UPF_upper_pp", "mean"),
                           kcal=("energy_kcal", "mean"))
    t2 = h.loc[(h["last"]-h["first"]).dt.days.lt(90) & h.days.ge(3)]
    return t2


def second_gut(d, first):
    s = samples(d)
    s = s[s.site.eq("gut")]
    taxa = json.loads((D / "gut_taxa.json").read_bytes())
    p = shared("gut_selected_abundance")
    source = PROJECT / f"data_qc/{W20}/access_receipts/005.json"
    check(json.loads(source.read_bytes())["source_sha256"] == sha(p), "selected gut source")
    a = read(p, KEY + ["sample_id", "site"] + taxa, d).merge(d[KEY], on=KEY, validate="many_to_one")
    z = s[KEY + ["sample_id", "mdate"]].merge(a, on=KEY + ["sample_id"], validate="one_to_one")
    check(len(z) == len(s) == len(a) and z.site.eq("gut").all(), "second visit lock")
    z = z.set_index(PID)
    x = z[taxa].to_numpy(float)
    check(np.isfinite(x).all() and (x >= 0).all() and np.allclose(x.sum(1), 1, atol=.001, rtol=0.), "wave2 abundance")
    x = x / x.sum(axis=1, keepdims=True)
    with load("gut.npz") as raw:
        check(raw["taxa"].tolist() == taxa, "gut dictionary")
        slots = pd.Index(raw["pid"]).get_indexer(z.index)
        check(np.all(slots >= 0), "baseline availability")
        b = raw["ab"][slots]
    g = pd.DataFrame({"gut_date": z.mdate, "gut_shannon": -(x*np.log(x, out=np.zeros_like(x), where=x>0)).sum(1),
                      "panel3": np.log1p(x[:, panel_indices(taxa)].sum(1)/1.e-4)}, index=z.index)
    folds = first.cv_fold.reindex(g.index).fillna(-1).to_numpy(int)
    check(np.array_equal(folds >= 0, first[ROLE].reindex(g.index).eq(DISC)), "folds")
    assets = json.loads((FIT / "receipt.json").read_bytes())["assets"]
    for m in ["gut_fiber", "gut_upf"]:
        values = np.full(len(g), np.nan)
        prior = values.copy()
        for j in np.unique(folds):
            use = folds == j
            fn = FIT / f"{m}_{j}.npz"
            check(sha(fn) == assets[fn.name], "score weight digest")
            with np.load(fn, allow_pickle=False) as f:
                values[use] = apply_score(x[use], f)
                prior[use] = apply_score(b[use], f)
        check(np.allclose(prior, first[m].reindex(g.index)), "baseline projection replay")
        g[m] = values
    return g


def main():
    start = time.monotonic()
    DEST.mkdir(exist_ok=True, parents=True)
    check(not (DEST/"inputs.json").exists(), "visit projection already built")
    data = scored()
    first = data.loc[data.eligible].set_index(PID)
    people = first.reset_index()[KEY].copy()
    people["research_stage"] = AWAY
    diet = second_diet(people)
    gut = second_gut(people, first)
    merged = first.join(gut.add_prefix("r_")).join(diet.add_prefix("r_"))
    merged["r_gap"] = (merged.r_gut_date-merged.gut_date).dt.days
    merged["r_ordered"] = (merged["last"].lt(merged.gut_date) & merged.gut_date.lt(merged.r_first)
                           & merged.r_last.lt(merged.r_gut_date) & merged.r_gap.ge(365))
    z = merged[merged.r_ordered]
    print("Repeat samples and QC diets", len(gut), len(diet),
          "paired diets", int(merged.r_fiber.notna().sum()),
          "paired dated ordered", len(z), "gap", z.r_gap.quantile([.1, .5, .9]).tolist())
    for role, g in merged.groupby(ROLE):
        print(role, "G2", g.r_gut_fiber.count(), "X2", g.r_fiber.count(), "ordered", int(g.r_ordered.sum()),
              "families", g.loc[g.r_ordered, FAM].nunique())
    dest = DEST / "visit.parquet"
    merged[[k for k in merged if k.startswith("r_")]].reset_index().to_parquet(dest, index=False)
    write(DEST/"inputs.json", dict(sha256=sha(dest), code=sha(STUDY/"repeat_inputs.py"),
                                 seconds=time.monotonic()-start))
    print("REPEAT INPUTS COMPLETE")


def repeated():
    p = DEST / "visit.parquet"
    check(sha(p) == json.loads((DEST/"inputs.json").read_bytes())["sha256"], "repeat cache digest")
    return pd.read_parquet(p).set_index(PID, verify_integrity=True)


if __name__ == "__main__":
    main()
