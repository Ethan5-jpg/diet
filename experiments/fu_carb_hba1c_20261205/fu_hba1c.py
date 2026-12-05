"""Transfer Fu et al.'s observational GNHS contrast to the HPP discovery roster.

Uses the previously frozen seven-taxon panel, existing QC'd food days, and
clinical HbA1c. Only aggregate diagnostics/results are written to disk.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from support import PAIRS, derive_physical_activity, derive_smoking_status, slope

KEY = ["participant_id", "cohort", "research_stage"]
PID = KEY[0]
PCT = ["carbohydrate_g_complete_sum", "lipid_g_complete_sum", "protein_g_complete_sum"]
ENERGY = "calories_kcal_complete_sum"
TAXA = ("s__Bacteroides_thetaiotaomicron", "s__Bacteroides_caccae",
        "s__Escherichia_coli", "s__Ruminococcus_gnavus",
        "s__Clostridiales_bacterium_1_7_47FAA", "s__Clostridium_symbiosum",
        "s__Enterocloster_bolteae")
COV = ["age", "sex", "bmi", "protein_pct", "activity", "smoking", "alcohol"]


def read(path, cols, select_baseline=True):
    filters = [("cohort", "=", "10k"), ("research_stage", "=", "00_00_visit")] if select_baseline else None
    frame = pq.read_table(path, columns=cols, filters=filters, pre_buffer=False,
                          use_threads=False).to_pandas(ignore_metadata=True)
    frame[PID] = frame[PID].astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)
    return frame.dropna(subset=[PID]).copy()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def date(series):
    return pd.to_datetime(series.astype("string").str.slice(0, 10), errors="coerce", format="%Y-%m-%d")


def consensus(frame, fields):
    group = frame.groupby(KEY, observed=True)
    return group[fields].first().where(group[fields].nunique().le(1)).reset_index()


def roster(panel):
    index = read(panel / "discovery_covariates_food_TRE_ONLY.parquet",
                 KEY + ["input_row", "split_unit_id", "final_role", "age_calendar_years", "sex_code"],
                 select_baseline=False)
    require(index.final_role.eq("discovery").all() and index.input_row.is_unique
            and not index.duplicated(KEY).any()
            and np.array_equal(index.input_row, np.arange(len(index))), "Discovery roster order or keys")
    labels = [s.rsplit("|", 1)[-1] for s in json.loads((panel / "gut_taxa.json").read_text())]
    require(all(labels.count(t) == 1 for t in TAXA), "Expected unique seven-taxon mapping")
    with np.load(panel / "gut_raw_TRE_ONLY.npz", allow_pickle=False) as matrix:
        values = np.array(matrix["abundance"], dtype=float)
    require(values.shape == (len(index), len(labels)), "Taxon matrix shape disagrees with roster")
    valid = np.isfinite(values).all(axis=1) & (values >= 0).all(axis=1)
    valid &= np.isclose(values.sum(axis=1), 1, rtol=0, atol=.001)
    now = index.cohort.eq("10k") & index.research_stage.eq("00_00_visit")
    score = values[:, [labels.index(t) for t in TAXA]].sum(axis=1)
    ecoli = values[:, labels.index("s__Escherichia_coli")]
    index = index.assign(score=np.where(valid, score, np.nan),
                         score_no_ecoli=np.where(valid, np.maximum(0, score - ecoli), np.nan))
    return index.loc[now].rename(columns={"age_calendar_years": "age", "sex_code": "sex"}).copy()


def diaries(index, shared):
    table = read(shared / "food_day_qc_TRE_ONLY.parquet", KEY + ["date", "energy_eligible", ENERGY, *PCT])
    table = table.merge(index[KEY], on=KEY, validate="many_to_one")
    table["date"] = date(table.date)
    table = table.dropna(subset=["date"])
    require(not table.duplicated(KEY + ["date"]).any(), "Diet day keys must be unique")
    first = table.groupby(KEY, observed=True).date.transform("min")
    macro = table[PCT].apply(pd.to_numeric, errors="coerce")
    energy = pd.to_numeric(table[ENERGY], errors="coerce")
    valid = table.energy_eligible.eq(True) & energy.between(500, 4000)
    valid &= np.isfinite(macro).all(axis=1) & macro.ge(0).all(axis=1)
    valid &= (table.date - first).dt.days.between(0, 13)
    ok = table.loc[valid, KEY + ["date"]].copy()
    ok[["carb_g", "fat_g", "protein_g"]] = macro.loc[valid, PCT].to_numpy()
    ok["energy"] = energy.loc[valid]
    d = ok.groupby(KEY, observed=True).agg(
        n_days=("date", "size"), start=("date", "min"), end=("date", "max"),
        carb_g=("carb_g", "sum"), fat_g=("fat_g", "sum"),
        protein_g=("protein_g", "sum"), energy=("energy", "sum")).reset_index()
    d = d.loc[d.n_days.ge(5) & d.carb_g.gt(0) & d.fat_g.gt(0)].copy()
    d["ratio"] = (4 * d.carb_g) / (9 * d.fat_g)
    d["protein_pct"] = 400 * d.protein_g / d.energy
    d["anchor"] = (d.start + (d.end - d.start) / 2).dt.floor("D")
    return d[KEY + ["n_days", "anchor", "ratio", "protein_pct"]]


def labs(anchors, raw, field, lower, upper):
    # Clinical blood draws have no usable visit tag. Link by participant/cohort
    # and the measured date, as in the archived HPP clinical-response analysis.
    lab_key = [PID, "cohort"]
    source = read(raw / "blood_tests/blood_tests.parquet", lab_key + ["collection_date", field],
                  select_baseline=False)
    source = source.loc[source.cohort.eq("10k")]
    source["lab_date"] = date(source.collection_date)
    source["y"] = pd.to_numeric(source[field], errors="coerce")
    source = source.loc[source.y.between(lower, upper)].dropna(subset=["lab_date"])
    values = source.groupby(lab_key + ["lab_date"], observed=True).y.agg(["first", "nunique"]).reset_index()
    values = values.loc[values["nunique"].eq(1)].rename(columns={"first": "y"}).drop(columns="nunique")
    paired = anchors[KEY + ["anchor"]].merge(values, on=lab_key, validate="one_to_many")
    paired["lag"] = (paired.lab_date - paired.anchor).dt.days
    paired["abs_lag"] = paired.lag.abs()
    return (paired.loc[paired.abs_lag.le(90)].sort_values(["abs_lag", "lab_date"])
            .drop_duplicates(KEY)[KEY + ["y", "lag", "abs_lag"]])


def covariates(raw):
    lifestyle = read(raw / "lifestyle_and_environment/lifestyle_and_environment.parquet",
                     KEY + PAIRS + ["smoking_current_status", "smoking_past_frequency", "alcohol_current_frequency"])
    lifestyle["activity"] = derive_physical_activity(lifestyle)
    lifestyle["smoking"] = derive_smoking_status(lifestyle.smoking_current_status,
                                                  lifestyle.smoking_past_frequency)
    alcohol = lifestyle.alcohol_current_frequency.astype("string").str.strip()
    lifestyle["alcohol"] = alcohol.mask(alcohol.str.lower().isin(
        ["", "-1", "-3", "-1.0", "-3.0", "do not know", "prefer not to answer"]))
    life = consensus(lifestyle, ["activity", "smoking", "alcohol"])
    bmi = read(raw / "anthropometrics/anthropometrics.parquet", KEY + ["bmi"])
    bmi["bmi"] = pd.to_numeric(bmi.bmi, errors="coerce").where(lambda s: s.between(10, 80))
    return life.merge(consensus(bmi, ["bmi"]), on=KEY, how="outer", validate="one_to_one")


def stool_date(shared):
    fields = ["site", "descriptive_sample_calendar_date", "date_conflict_between_linked_sources"]
    rows = read(shared / "sample_registry_TRE_ONLY.parquet", KEY + fields)
    rows = rows.loc[rows.site.eq("gut") & rows.date_conflict_between_linked_sources.eq(False)].copy()
    rows["stool_date"] = date(rows.descriptive_sample_calendar_date)
    return consensus(rows, ["stool_date"])


def standardize(series):
    sd = series.std(ddof=1)
    require(np.isfinite(sd) and sd > 0, "No variation for a registered predictor")
    return (series - series.mean()) / sd


def associations(sample, cutoff, source="score", continuous=False):
    data = sample.assign(high=(sample.ratio > cutoff).astype(int),
                         score_z=standardize(sample[source]),
                         logratio_z=standardize(np.log(sample.ratio)))
    counts = [int(data.high.eq(k).sum()) for k in (0, 1)]
    require(min(counts) >= 30 and data.split_unit_id.nunique() >= 60, "Too few analyzable families or exposure support")
    numeric = ["age", "bmi", "protein_pct", "activity"]
    discrete = pd.get_dummies(data[["sex", "smoking", "alcohol"]].astype("string"),
                              drop_first=True, dtype=float)
    data = data.join(discrete)
    adjustment = numeric + list(discrete.columns)
    out = {"n": len(data), "families": int(data.split_unit_id.nunique()),
           "low_high_n": counts, "score_sd_pct_abundance": float(data[source].std(ddof=1) * 100)}

    def summarize(terms, effect):
        result = slope(data, "y", terms, effect)
        return {"beta": result["beta"], "ci": [result["lo"], result["hi"]], "p": result["p"]}

    if continuous:
        data["score_logratio"] = data.score_z * data.logratio_z
        terms = ["score_z", "logratio_z", "score_logratio", *adjustment]
        out["interaction_per_sd_logratio"] = summarize(terms, "score_logratio")
    else:
        interacted = data[adjustment].mul(data.high, axis=0).add_prefix("high_of_")
        data = data.join(interacted)
        data["score_high"] = data.score_z * data.high
        data["score_low"] = data.score_z * (1 - data.high)
        common = ["score_z", "high", *adjustment, *interacted.columns]
        low_terms = common + ["score_high"]
        out["low"] = summarize(low_terms, "score_z")
        out["high"] = summarize(common + ["score_low"], "score_z")
        out["high_minus_low"] = summarize(low_terms, "score_high")
        require(np.isclose(out["high"]["beta"] - out["low"]["beta"], out["high_minus_low"]["beta"]),
                "Subgroup slopes do not agree with the registered interaction contrast")
    return out


def self_check():
    random = np.random.default_rng(7)
    n = 800
    ratio = random.uniform(1, 4, n)
    score = random.uniform(0, 1, n)
    high = ratio > 2.5
    y = 5 + (-.25 + .75 * high) * score + random.normal(scale=.1, size=n)
    data = pd.DataFrame(dict(score=score, ratio=ratio, age=random.uniform(35, 65, n),
        sex=random.choice([0, 1], n), bmi=random.uniform(19, 40, n),
        protein_pct=random.uniform(10, 24, n), activity=random.uniform(4, 100, n),
        smoking=random.choice(["never", "current"], n),
        alcohol=np.where(high, "occasionally", "never"), y=y, split_unit_id=np.arange(n) // 2))
    result = associations(data, 2.5)
    require(result["n"] == n and result["families"] == n // 2 and result["low"]["beta"] < 0
            and result["high"]["beta"] > 0 and result["high_minus_low"]["ci"][0] > 0,
            "Synthetic subgroup-contrast check failed")
    print("Synthetic subgroup, interaction, redundant nuisance and clustered CI checks passed", flush=True)


def main(project_root, raw, destination):
    shared = project_root / "analysis/shared"
    panel = project_root / "collaborator_handoff_20261102_v1/inputs/discovery_v2"
    people = roster(panel)
    eating = diaries(people, shared)
    diet_gut = people.merge(eating, on=KEY, validate="one_to_one").dropna(subset=["score"])
    hba = labs(eating, raw, "bt__hba1c_float_value", 3, 18)
    joined = diet_gut.merge(hba, on=KEY, validate="one_to_one")
    joined = joined.merge(covariates(raw), on=KEY, how="left", validate="one_to_one")
    joined = joined.merge(stool_date(shared), on=KEY, how="left", validate="one_to_one")
    joined["stool_lag"] = (joined.stool_date - joined.anchor).dt.days
    eligible = joined.dropna(subset=COV + ["split_unit_id"]).copy()
    eligible = eligible.loc[eligible.sex.isin([0, 1])].copy()
    if eligible.empty:
        print("NO_COMPLETE_RECORDS", len(people), len(eating), len(diet_gut), len(joined), flush=True)
        print("COVARIATE_AVAILABILITY", joined[COV].count().to_dict(), flush=True)
        raise ValueError("No complete records under the registered model")
    cutoff = float(eligible.ratio.median())
    split_cols = {name: int(joined[name].notna().sum()) for name in COV}
    out = {"flow": {"discovery_10k_baseline": len(people), "valid_diet": len(eating),
                    "valid_diet_gut": len(diet_gut), "hba1c_pair": len(joined),
                    "complete": len(eligible), "available_covariates": split_cols,
                    "median_diary_days": float(eligible.n_days.median()),
                    "median_abs_hba1c_lag_days": float(eligible.abs_lag.median()),
                    "known_stool_handoff_date": int(eligible.stool_lag.notna().sum())},
           "cutoff_carb_fat_energy_ratio": cutoff}
    checks = {"median_split": eligible,
              "continuous_logratio": eligible,
              "exclude_ecoli": eligible,
              "at_least_10_days": eligible.loc[eligible.n_days.ge(10)],
              "hba1c_within_30d": eligible.loc[eligible.abs_lag.le(30)],
              "stool_handoff_within_90d": eligible.loc[eligible.stool_lag.abs().le(90)]}
    for name, sample in checks.items():
        try:
            out[name] = associations(sample, cutoff, source="score_no_ecoli" if name == "exclude_ecoli" else "score",
                                     continuous=name == "continuous_logratio")
        except ValueError as exc:
            out[name] = {"n": len(sample), "status": str(exc)}
    destination.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("FU_HBA1C_RESULT", destination.name, flush=True)
    for name, item in out.items():
        if not isinstance(item, dict) or "n" not in item:
            print(name, json.dumps(item, separators=(",", ":")), flush=True)
            continue
        print(name, "n=", item["n"], "families=", item.get("families"),
              "groups=", item.get("low_high_n"), item.get("status", ""), flush=True)
        for effect in ("low", "high", "high_minus_low", "interaction_per_sd_logratio"):
            if effect in item:
                row = item[effect]
                print(" ", effect, "%.6f [%.6f, %.6f] p=%.5g" %
                      (row["beta"], *row["ci"], row["p"]), flush=True)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, help="HPP multisystem project directory inside TRE")
    parser.add_argument("--data-root", type=Path, default=Path.home() / "studies/hpp_datasets")
    parser.add_argument("--output", type=Path, help="Aggregate results JSON inside TRE")
    parser.add_argument("--self-check", action="store_true", help="Run the synthetic check without reading TRE data")
    args = parser.parse_args()
    if not args.self_check and (args.project_root is None or args.output is None):
        parser.error("--project-root and --output are required for a TRE run")
    self_check()
    if not args.self_check:
        main(args.project_root, args.data_root, args.output)


if __name__ == "__main__":
    cli()
