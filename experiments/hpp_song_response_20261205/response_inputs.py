"""Assemble verified HPP observational response labels inside the TRE."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

_fu_experiment = Path(__file__).resolve().parents[1] / "fu_carb_hba1c_20261205"
sys.path.insert(0, str(_fu_experiment))
try:
    from fu_hba1c import KEY, PID, date as dates, read, roster
finally:
    sys.path.pop(0)

DAY = KEY + ["date"]
BIO = [PID, "cohort"]
RAW_FIBER = "dietary_fiber_g_complete_sum"
ENERGY = "calories_kcal_complete_sum"
CARB = "carbohydrate_g_complete_sum"
A1C = "bt__hba1c_float_value"


def food_days(people, shared):
    t = read(shared / "food_day_qc_TRE_ONLY.parquet",
             DAY + ["energy_eligible", ENERGY, CARB, RAW_FIBER], select_baseline=False)
    t = t.merge(people[BIO], on=BIO, validate="many_to_one")
    t = t.loc[t.research_stage.isin(["00_00_visit", "02_00_visit"])].copy()
    t["date"] = dates(t.date)
    t = t.dropna(subset=["date"])
    if t.duplicated(DAY).any():
        raise ValueError("Diet calendar days are not unique")
    start = t.groupby(KEY, observed=True).date.transform("min")
    t = t.loc[t.energy_eligible.eq(True) & t[ENERGY].between(500, 4000)
              & t[RAW_FIBER].ge(0) & t[CARB].ge(0)
              & (4 * t[CARB]).le(t[ENERGY])
              & (t.date - start).dt.days.between(0, 13)].copy()
    t["density"] = 1000 * t[RAW_FIBER] / t[ENERGY]
    t["carb_share"] = 400 * t[CARB] / t[ENERGY]
    return t.rename(columns={ENERGY: "energy", RAW_FIBER: "fiber"})


def summarized_diet(days):
    out = days.groupby(KEY, observed=True).agg(diary_n=("date", "size"),
            t0=("date", "min"), tlast=("date", "max"), fiber_g=("fiber", "sum"),
            logged_energy=("energy", "sum")).reset_index()
    out = out.loc[out.diary_n.ge(5)].copy()
    out["anchor"] = (out.t0 + (out.tlast - out.t0)/2).dt.floor("D")
    out["density_visit"] = 1000 * out.fiber_g / out.logged_energy
    return out


def clinical_values(path, keys, field, low, high):
    t = read(path, keys + ["collection_date", field], select_baseline=False)
    t["measure_date"] = dates(t.collection_date)
    t["value"] = pd.to_numeric(t[field], errors="coerce")
    t = t.loc[t.value.between(low, high)].dropna(subset=["measure_date"])
    g = t.groupby(keys + ["measure_date"], observed=True).value.agg(["first", "nunique"]).reset_index()
    return g.loc[g["nunique"].eq(1)].rename(columns={"first": "value"}).drop(columns="nunique")


def align(anchors, values, keys, lower, upper, tag):
    if anchors.duplicated(keys).any():
        raise ValueError("Attempted to pair clinical records to duplicate reference dates")
    z = anchors[KEY + ["anchor"]].merge(values, on=keys, validate="one_to_many")
    z["lag"] = (z.measure_date-z.anchor).dt.days
    z = z.loc[z.lag.between(lower, upper)].copy()
    z["distance"] = z.lag.abs()
    z = z.sort_values(["distance", "measure_date"]).drop_duplicates(KEY)
    return z[KEY + ["value", "measure_date"]].rename(columns={"value": tag, "measure_date": tag + "_date"})


def stool_dates(shared):
    f = ["site", "descriptive_sample_calendar_date", "date_conflict_between_linked_sources", "sample_lock_status"]
    r = read(shared / "sample_registry_TRE_ONLY.parquet", KEY + f)
    r = r.loc[r.site.eq("gut") & r.date_conflict_between_linked_sources.eq(False)
              & r.sample_lock_status.eq("locked_W13_independent_full_source_verification_passed")].copy()
    r["stool_date"] = dates(r.descriptive_sample_calendar_date)
    if r.duplicated(KEY).any():
        raise ValueError("More than one verified stool record per participant and visit")
    return r[KEY + ["stool_date"]]


def longitudinal(people, profiles, visits, a1c, bmi):
    keys = [*BIO, "anchor", "density_visit", "diary_n"]
    baseline = visits.loc[visits.research_stage.eq("00_00_visit"), KEY + ["anchor", "density_visit", "diary_n"]].copy()
    follow = visits.loc[visits.research_stage.eq("02_00_visit"), keys + ["research_stage"]].copy()
    pairs = baseline.merge(follow[keys], on=BIO, suffixes=("", "_later"), validate="one_to_one")
    baseline_labs = align(baseline, a1c, BIO, -90, 90, "hba1c")
    later_labs = align(follow, a1c, BIO, -90, 90, "hba1c_later").drop(columns="research_stage")
    paired = pairs.merge(baseline_labs, on=KEY, validate="one_to_one").merge(later_labs, on=BIO, validate="one_to_one")
    bmi_link = align(baseline, bmi, KEY, -90, 90, "bmi")
    eligible = paired.merge(bmi_link, on=KEY, validate="one_to_one").merge(
        people[KEY+["input_row", "split_unit_id", "age", "sex", "stool_date"]], on=KEY, validate="one_to_one")
    eligible["gap"] = (eligible.hba1c_later_date - eligible.hba1c_date).dt.days
    latest_baseline = eligible[["stool_date", "hba1c_date", "bmi_date", "anchor"]].max(axis=1)
    eligible = eligible.loc[eligible.gap.between(90, 1460)
               & (eligible.hba1c_later_date-latest_baseline).dt.days.ge(90)
               & (eligible.stool_date-eligible.anchor).dt.days.abs().le(90)].copy()
    eligible = complete(eligible, profiles)
    eligible["diet_change"] = eligible.density_visit_later-eligible.density_visit
    eligible["response"] = eligible.hba1c_later-eligible.hba1c
    increase = eligible.loc[eligible.diet_change.ge(3)].copy()
    audit = {"paired_diaries_5d": len(pairs), "two_aligned_hba1c": len(paired),
             "complete_timed_clinical_gut": len(eligible), "fiber_increase_ge3": len(increase)}
    if len(increase):
        audit["median_hba1c_gap_days"] = float(increase.gap.median())
        audit["median_fiber_increase"] = float(increase.diet_change.median())
    return {"followup_hba1c_after_fiber_increase": increase}, audit


def daily_pairs(table):
    vals = table[["density", "carb_share", "energy", "glucose"]].to_numpy(float)
    i, j = np.triu_indices(len(vals), 1)
    high = np.where(vals[i, 0] >= vals[j, 0], i, j)
    low = np.where(high == i, j, i)
    delta = vals[high] - vals[low]
    energy_gap = np.abs(np.log(vals[high, 2] / vals[low, 2]))
    acceptable = (delta[:, 0] >= 3.) & (np.abs(delta[:, 1]) <= 10.) & (energy_gap <= np.log(1.5))
    cost = np.abs(delta[:, 0] - 5) / 5 + np.abs(delta[:, 1]) / 10 + energy_gap / np.log(1.5)
    chosen, occupied = [], set()
    for k in np.where(acceptable)[0][np.argsort(cost[acceptable], kind="stable")]:
        a, b = int(high[k]), int(low[k])
        if a not in occupied and b not in occupied:
            chosen.append(k)
            occupied.update([a, b])
    if not chosen:
        return 0, np.nan, np.nan
    d = delta[chosen]
    # A no-intercept slope across disjoint high-minus-low day pairs.
    return len(chosen), float(5 * (d[:,0] @ d[:,3]) / (d[:,0] @ d[:,0])), float(np.mean(d[:,0]))


def labels(frame):
    result = []
    for row, sample in frame.sort_values("date").groupby("input_row", sort=False):
        n_pairs, slope, gap = daily_pairs(sample)
        half = len(sample)//2
        _, early, _ = daily_pairs(sample.iloc[:half])
        _, late, _ = daily_pairs(sample.iloc[half:])
        result.append((row, len(sample), n_pairs, slope, gap, early, late))
    return pd.DataFrame(result, columns=["input_row", "n_days", "pairs", "response", "dose_gap",
                                         "early_response", "late_response"])


def complete(frame, profiles):
    f = frame.dropna(subset=["input_row", "split_unit_id", "age", "sex", "hba1c", "bmi"]).copy()
    valid = np.isfinite(profiles).all(axis=1) & (profiles >= 0).all(axis=1)
    valid &= np.isclose(profiles.sum(axis=1), 1., atol=.001, rtol=0)
    return f.loc[f.sex.isin([0,1]) & valid[f.input_row.to_numpy(int)]].reset_index(drop=True)


def shortterm(people, profiles, days, a1c, bmi, daily):
    cgm = read(daily / "cgm_days_discovery_TRE_ONLY.parquet",
               DAY + ["Y_value","base_eligible"])
    cgm["date"] = dates(cgm.date)
    cgm = cgm.loc[cgm.base_eligible.eq(True) & np.isfinite(cgm.Y_value)].dropna(subset=["date"])
    joint = days.merge(cgm[DAY + ["Y_value"]], on=DAY, validate="one_to_one").rename(columns={"Y_value":"glucose"})
    anchor = joint.groupby(KEY, observed=True).date.min().rename("anchor").reset_index()
    both = anchor.merge(align(anchor, a1c, BIO, -365, 0,"hba1c"), on=KEY, validate="one_to_one")
    both = both.merge(align(anchor, bmi, KEY, -90, 0,"bmi"), on=KEY, validate="one_to_one")
    base = people.merge(both, on=KEY, validate="one_to_one")
    base = complete(base, profiles)
    base = base.loc[(base.stool_date-base.anchor).dt.days.abs().le(30)].copy()
    timed = joint.merge(base[KEY + ["input_row","stool_date"]], on=KEY, validate="many_to_one")
    all_labels = labels(timed)
    observed = base.merge(all_labels.loc[all_labels.pairs.ge(2)], on="input_row", validate="one_to_one")
    prospective = labels(timed.loc[timed.date.gt(timed.stool_date)])
    afterwards = base.merge(prospective.loc[prospective.pairs.ge(2)], on="input_row", validate="one_to_one")
    audit = {"valid_diet_cgm_people": len(anchor), "prior_hba1c_and_bmi": len(both),
             "stool_within_30d_of_first_day": len(base), "two_matched_pairs_same_visit": len(observed),
             "one_pair_after_stool": int(prospective.pairs.ge(1).sum()),
             "two_matched_pairs_after_stool": len(afterwards),
             "two_pairs_after_stool_with_both_early_late_labels": int(afterwards[["early_response","late_response"]].notna().all(axis=1).sum())}
    return {"cgm_matched_days_same_visit": observed,
            "cgm_matched_days_post_stool": afterwards}, audit


def assemble(project_root, data_root):
    shared = project_root / "analysis/shared"
    inputs = project_root / "collaborator_handoff_20261102_v1/inputs"
    panel = inputs / "discovery_v2"
    people = roster(panel).merge(stool_dates(shared), on=KEY, how="left", validate="one_to_one")
    with np.load(panel / "gut_raw_TRE_ONLY.npz", allow_pickle=False) as f:
        profiles = f["abundance"].astype(float)
    a1c = clinical_values(data_root / "blood_tests/blood_tests.parquet", BIO, A1C, 3, 18)
    bmi = clinical_values(data_root / "anthropometrics/anthropometrics.parquet", KEY, "bmi", 10, 80)
    days = food_days(people, shared)
    visits = summarized_diet(days)
    labs, audit = longitudinal(people, profiles, visits, a1c, bmi)
    cgm, audit2 = shortterm(people, profiles, days, a1c, bmi, inputs / "daily")
    return profiles, {**labs, **cgm}, {"longitudinal":audit,"shortterm_cgm":audit2}
