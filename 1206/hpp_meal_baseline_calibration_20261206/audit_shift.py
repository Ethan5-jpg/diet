"""Audit the premeal glucose shift in the original chronological household split."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MEALS = HERE.parent / "hpp_meal_partition_20261206"
RECEIPT = HERE.parent / "hpp_meal_outside_roster_20261206/frozen_prediction_receipt.json"
ORIGINAL_SHA = "3858e6d0cdd4d914106d5478bfe773d7136ecb2c0b74d6975447728f30e25f48"
sys.path.insert(0, str(MEALS))
import compare_meals as original

PID = "participant_id"
Y_PRE = "baseline_glucose"
ZONE = "Asia/Jerusalem"
SPLIT_FIELDS = [PID, "split_unit_id", "day", "final_role"]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, result):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


def split_cache(cache, columns):
    if digest(MEALS / "compare_meals.py") != ORIGINAL_SHA:
        raise ValueError("Historical model source fingerprint changed")
    if digest(cache) != json.loads(RECEIPT.read_bytes())["discovery_sha256"]:
        raise ValueError("Historical meal cache fingerprint changed")
    d = pd.read_parquet(cache, columns=list(dict.fromkeys(SPLIT_FIELDS + columns)))
    if not d.final_role.eq("discovery").all() or d[SPLIT_FIELDS].isna().any().any():
        raise ValueError("Unexpected discovery role, date or identity")
    ((early, late),) = original.partitions(d, "later_calendar")
    counts = [(int(d.loc[mask, PID].nunique()), int(d.loc[mask, "split_unit_id"].nunique()), int(mask.sum()))
              for mask in (early, late)]
    if counts != [(2788, 2535, 57158), (924, 861, 16899)]:
        raise ValueError(f"Chronological split differs from the archive: {counts}")
    if (d.loc[early, "day"].max() != pd.Timestamp("2021-11-18")
            or d.loc[late, "day"].min() != pd.Timestamp("2021-11-19")
            or set(d.loc[early, "split_unit_id"]) & set(d.loc[late, "split_unit_id"])):
        raise ValueError("Original date or family separation did not validate")
    return d, early, late


def device_for_trace(project, d):
    trace = [PID, "trace_start_day", "trace_end_day"]
    observed = d[trace].drop_duplicates()
    if observed.duplicated(PID).any():
        raise ValueError("Original meal cache has multiple traces per participant")
    cols = [PID, "connection_id", "first_observed", "last_observed", "device", "selected_connection"]
    qc = pd.read_parquet(project / "data_qc/cgm_point_connection_QC.parquet", columns=cols,
                         filters=[("cohort", "=", "10k"), ("research_stage", "=", "00_00_visit")])
    qc = qc.loc[qc[PID].notna()].copy()
    qc[PID] = qc[PID].astype("int64")
    for column, source in zip(trace[1:], ("first_observed", "last_observed")):
        qc[column] = pd.to_datetime(qc[source], utc=True).dt.tz_convert(ZONE).dt.tz_localize(None).dt.normalize()
    match = observed.merge(qc, on=trace, validate="one_to_many")
    match = match.loc[~match[PID].duplicated(keep=False)]
    device = d[PID].map(match.set_index(PID).device)
    return device.astype("string").fillna("unmatched"), int(match.selected_connection.eq(True).sum())


def weighted(d, field):
    return float(np.average(d[field], weights=d.weight))


def profile(d):
    return dict(
        people=int(d[PID].nunique()), meals=len(d), premeal=weighted(d, Y_PRE),
        energy_kcal=weighted(d, "energy_kcal"), carb_g=weighted(d, "carb"),
        fiber_density=weighted(d, "fiber_density"), gap_minutes=weighted(d, "gap_minutes"),
        meals_per_person=float(len(d) / d[PID].nunique()),
    )


def standardize(d, keys, min_people=20):
    # Give each cohort equal influence on the common-support reference distribution.
    grouped = d.assign(weighted_pre=d.weight*d[Y_PRE]).groupby(["epoch"] + keys, observed=True)
    grouped = grouped.agg(people=(PID, "nunique"), mass=("weight", "sum"), glucose=("weighted_pre", "sum"))
    early, late = [grouped.xs(epoch, level="epoch").add_suffix("_" + epoch) for epoch in ("early", "late")]
    both = early.join(late, how="inner")
    both = both.loc[(both.people_early >= min_people) & (both.people_late >= min_people)]
    if both.empty:
        return dict(strata=0)
    w0, w1 = both.mass_early, both.mass_late
    m0, m1 = both.glucose_early/w0, both.glucose_late/w1
    reference = (w0/w0.sum() + w1/w1.sum())/2
    if len(keys) == 1:
        overlap = d[keys[0]].isin(both.index)
    else:
        overlap = pd.MultiIndex.from_frame(d[keys]).isin(both.index)
    return dict(
        strata=len(both), min_people_per_epoch_per_stratum=min_people,
        early_people=int(d.loc[overlap & d.epoch.eq("early"), PID].nunique()),
        late_people=int(d.loc[overlap & d.epoch.eq("late"), PID].nunique()),
        early_weight_share=float(w0.sum()/d.loc[d.epoch.eq("early"), "weight"].sum()),
        late_weight_share=float(w1.sum()/d.loc[d.epoch.eq("late"), "weight"].sum()),
        raw_gap_on_support_mgdl=float(np.average(m1, weights=w1)-np.average(m0, weights=w0)),
        standardized_gap_mgdl=float(reference @ (m1-m0)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "project", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    columns = [Y_PRE, "trace_start_day", "trace_end_day"] + original.MEAL
    d, early, late = split_cache(args.cache, columns)
    d = d.loc[early | late].copy()
    d["epoch"] = np.where(early[early | late], "early", "late")
    d["weight"] = 1/d.groupby(PID)[PID].transform("size")
    d["device"], selected = device_for_trace(args.project, d)
    d["energy_kcal"] = np.exp(d.log_energy)
    d["gap_minutes"] = np.expm1(d.log_gap)
    clock = np.mod(np.arctan2(d.hour_sin, d.hour_cos)*12/np.pi + 1e-8, 24)
    d["hour"] = np.select(
        [(clock >= 6) & (clock < 10), (clock >= 10) & (clock < 15), (clock >= 15) & (clock < 21)],
        ["06–10", "10–15", "15–21"], default="21–06",
    )
    d["gap_group"] = d.gap_minutes >= 240
    d["carb_fraction"] = 4*d.carb/d.energy_kcal
    training = d.epoch.eq("early")
    for field in ("energy_kcal", "carb_fraction"):
        d[field + "_group"] = d[field] >= d.loc[training, field].median()
    meal = ["hour", "gap_group", "energy_kcal_group", "carb_fraction_group"]
    profiles = {epoch: profile(group) for epoch, group in d.groupby("epoch")}
    devices = {epoch: {str(k): profile(v) for k, v in group.groupby("device", observed=True)}
               for epoch, group in d.groupby("epoch")}
    hours = {epoch: {str(k): profile(v) for k, v in group.groupby("hour")}
             for epoch, group in d.groupby("epoch")}
    known = d.loc[d.device.ne("unmatched")].copy()
    result = dict(
        profiles=profiles, gap_mgdl=profiles["late"]["premeal"]-profiles["early"]["premeal"],
        devices=devices, meal_hours=hours, matches_selected_qc_connection=selected,
        standardized={"device": standardize(known, ["device"]), "meal": standardize(d, meal),
                      "device_and_meal": standardize(known, ["device"] + meal)},
    )
    write_json(args.output, result)
    print("MEAL_SHIFT_AUDIT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
