"""Count HPP visit records that can support a temporally ordered mediation study."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PID, VISIT = "participant_id", "research_stage"
KEY = [PID, VISIT]
BASE = "00_00_visit"
LOCK = "locked_W13_independent_full_source_verification_passed"


def calendar(column):
    return pd.to_datetime(column, errors="raise", utc=True).dt.tz_convert(None).dt.normalize()


def people(frame):
    return int(frame[PID].nunique())


def measure(project, dataset):
    shared = project/"analysis/shared/sample_registry_TRE_ONLY.parquet"
    samples = pd.read_parquet(shared, filters=[("cohort","=","10k")], columns=KEY+[
        "site","sample_lock_status","abundance_calendar_date","linked_index_calendar_date",
        "date_conflict_between_linked_sources"])
    samples = samples.loc[samples.sample_lock_status.eq(LOCK)].copy()
    samples["date"] = calendar(samples.abundance_calendar_date.fillna(samples.linked_index_calendar_date))
    samples.loc[samples.date_conflict_between_linked_sources.fillna(False), "date"] = pd.NaT
    wide = samples.pivot(index=KEY, columns="site", values="date").reset_index()
    paired = wide.dropna(subset=["oral","gut"]).copy()
    paired["first_sample"] = paired[["oral","gut"]].min(axis=1)
    paired["last_sample"] = paired[["oral","gut"]].max(axis=1)
    close = paired.loc[(paired.last_sample-paired.first_sample).dt.days.le(14)]
    base = close.loc[close[VISIT].eq(BASE), [PID,"last_sample"]].rename(columns={"last_sample":"baseline_sample"})
    repeat = close.loc[~close[VISIT].eq(BASE)].merge(base, on=PID, how="inner", validate="many_to_one")
    repeat = repeat.loc[(repeat.first_sample-repeat.baseline_sample).dt.days.ge(90)].copy()
    result = dict(locked_dual_site_dated_people=people(paired), dated_visits_by_stage={
        str(stage): people(group) for stage,group in paired.groupby(VISIT)},
        paired_baseline_with_another_pair_90d_later_people=people(repeat))
    if repeat.empty:
        return dict(**result, repeat_with_preceding_diet_people=0, ordered_diet_microbiome_hba1c_people=0)

    manifest = json.loads((project/"data_qc/w14_eligibility_20261029/preflight_TRE_ONLY.json").read_bytes())
    food_path = Path(manifest["inputs"]["food_daily"]["path"])
    food = pd.read_parquet(food_path, columns=KEY+["date","primary_day"],
                           filters=[("cohort","=","10k")])
    food["date"] = calendar(food.date)
    food = food.loc[food.primary_day.eq(True)].dropna(subset=["date"])
    blood_path = dataset/"blood_tests/blood_tests.parquet"
    names = pq.ParquetFile(blood_path).schema_arrow.names
    field, = [name for name in names if name.lower().replace("_","")=="bthba1cfloatvalue"]
    blood = pd.read_parquet(blood_path,columns=[PID,"collection_date",field],filters=[("cohort","=","10k")])
    blood["date"] = calendar(blood.collection_date)
    blood = blood.loc[pd.to_numeric(blood[field], errors="raise").gt(0)].dropna(subset=["date"])
    has_diet, has_lab = set(), set()
    d_by_person = {pid: group.date.drop_duplicates().to_numpy() for pid,group in food.groupby(PID)}
    a_by_person = {pid: group.date.drop_duplicates().to_numpy() for pid,group in blood.groupby(PID)}
    for row in repeat.itertuples(index=False):
        diet = d_by_person.get(row.participant_id)
        if diet is None:
            continue
        earliest = max(row.first_sample-pd.Timedelta(days=90), row.baseline_sample+pd.Timedelta(days=1))
        eligible = diet[(diet >= earliest.to_datetime64()) & (diet < row.first_sample.to_datetime64())]
        if len(eligible) < 7:
            continue
        has_diet.add(row.participant_id)
        labs = a_by_person.get(row.participant_id, np.empty(0, dtype="datetime64[ns]"))
        before = (labs < eligible.min()) & (labs >= eligible.min()-np.timedelta64(365,"D"))
        after = ((labs >= row.last_sample.to_datetime64()+np.timedelta64(90,"D"))
                 & (labs <= row.last_sample.to_datetime64()+np.timedelta64(365,"D")))
        if before.any() and after.any():
            has_lab.add(row.participant_id)
    return dict(**result, repeat_with_preceding_diet_people=len(has_diet),
                ordered_diet_microbiome_hba1c_people=len(has_lab))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = measure(args.project, args.dataset)
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(data, indent=2, sort_keys=True)+"\n")
    print(json.dumps(data, sort_keys=True))


if __name__ == "__main__":
    main()
