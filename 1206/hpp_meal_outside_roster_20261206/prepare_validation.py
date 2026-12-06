"""Build the HPP meal validation cohort outside the frozen roster."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"hpp_meal_partition_20261206"))
import prepare_meals as prior
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

KEY = prior.KEY
AGE_SEX = ["age_calendar_years","sex_code"]
GROUP = "observed_related_group_id"
IDENTITY = ["meal_row","participant_id","split_unit_id"]
OUTCOMES = ["baseline_glucose","net_mean"]


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def save_json(path, data):
    with path.open("x",encoding="utf-8") as stream:
        json.dump(data,stream,indent=2,allow_nan=False)
        stream.write("\n")


def project(path, columns):
    d = pq.ParquetFile(path,pre_buffer=False).read(columns=columns,use_threads=False).to_pandas(ignore_metadata=True)
    d["participant_id"] = pd.to_numeric(d.participant_id,errors="raise").astype("int64")
    return d


def same_visit(d):
    return d.loc[d.cohort.eq("10k") & d.research_stage.eq("00_00_visit")].copy()


def matched_days(shared):
    food = same_visit(project(shared/"food_daily_TRE_ONLY.parquet",KEY+["date","energy_eligible","fiber_eligible"]))
    cgm = same_visit(project(shared/"cgm_daily_TRE_ONLY.parquet",KEY+["date","cgm_day_eligible"]))
    keys = KEY+["date"]
    qualified = food.loc[food.energy_eligible.eq(True) & food.fiber_eligible.eq(True),keys]
    both = qualified.merge(cgm.loc[cgm.cgm_day_eligible.eq(True),keys],on=keys,validate="one_to_one")
    by_person = both.groupby("participant_id").size()
    return by_person.loc[by_person.ge(3)]


def history_members(memberships):
    members = set()
    seen = {}
    for file in memberships:
        if not file.is_file():
            seen[str(file)] = {"present":False}
            continue
        columns = list(pd.read_csv(file,nrows=0))
        use = [c for c in KEY if c in columns]
        if "participant_id" not in use:
            raise ValueError("Historical membership must declare participant_id")
        rows = pd.read_csv(file,usecols=use)
        for column,value in prior.STAGE.items():
            if column in use:
                rows = rows.loc[rows[column].eq(value)]
        group = set(pd.to_numeric(rows.participant_id,errors="raise").dropna().astype(int))
        members.update(group)
        seen[str(file)] = {"present":True,"people":len(group),"sha256":digest(file)}
    return members,seen


def eligibility(project_root, dataset, memberships, audit):
    shared = project_root/"analysis/shared"
    roles_path = project_root/"collaborator_handoff_20261102_v1/inputs/discovery_v2/roles_v2_full_TRE_ONLY.parquet"
    pointer = project_root/"config/w20_simplified_20261101_v2/active_execution.json"
    fingerprint = json.loads(pointer.read_text())["roles_sha256"]
    if digest(roles_path)!=fingerprint:
        raise ValueError("Frozen roster hash differs")
    roles = same_visit(project(roles_path,KEY+["split_unit_id","final_role"]))
    if roles.participant_id.duplicated().any() or set(roles.final_role)!={"discovery","confirmation_reserved"}:
        raise ValueError("Unexpected frozen roster")
    related = project(project_root/"freeze/known_related_membership_TRE_ONLY.parquet",["participant_id","cohort","split_unit_id"])
    blocked = set(related.loc[related.cohort.eq("10k") & related.split_unit_id.isin(roles.split_unit_id),"participant_id"])
    if not set(roles.participant_id).issubset(blocked):
        raise ValueError("Frozen roster screening failed")
    daily_support = matched_days(shared)
    unassigned = daily_support.index.difference(pd.Index(roles.participant_id))
    stool = prior.find_stool(dataset,unassigned,audit)
    off_roster_cohort = stool.loc[~stool.index.isin(blocked)].copy()
    audit.update(frozen_roster_sha256=fingerprint,
                 initial_off_roster_people=len(stool),
                 after_frozen_family_exclusion=len(off_roster_cohort))

    meta = same_visit(project(shared/"covariate_registry_TRE_ONLY.parquet",KEY+AGE_SEX+[GROUP]))
    meta = meta.set_index("participant_id",verify_integrity=True)
    archived_groups = set(meta.reindex(roles.participant_id)[GROUP].dropna())
    older_members, sources = history_members(memberships)
    historical_groups = set(meta.reindex(list(older_members))[GROUP].dropna())
    candidate = off_roster_cohort.join(meta[AGE_SEX+[GROUP]],how="left",validate="one_to_one")
    known_group = candidate[GROUP].notna()
    crosses = candidate[GROUP].isin(archived_groups)
    historical = candidate.index.isin(older_members) | candidate[GROUP].isin(historical_groups)
    age_sex = candidate.age_calendar_years.notna() & candidate.sex_code.isin([0,1])
    audit.update(missing_household_metadata=int((~known_group).sum()),
                 additional_known_relationship_to_frozen=int(crosses.sum()),
                 known_older_direct_or_family_overlap=int((known_group & ~crosses & historical).sum()),
                 available_older_memberships=sources,
                 older_membership_families_resolved=len(historical_groups),
                 historical_nonuse_verified=False)
    candidate = candidate.loc[known_group & ~crosses & ~historical & age_sex].copy()
    candidate["split_unit_id"] = "w11:"+candidate[GROUP].astype(str)
    audit["after_age_sex_and_history_checks"] = len(candidate)
    audit["historical_unexposed_claim"]="Outside the frozen roster and known family links; complete early meal history is unverified"
    return candidate.drop(columns=GROUP)


def reconstruct(dataset, candidate, reference, workers, audit):
    sys.path.insert(0,str(reference))
    from hppmeal import cgm
    config = json.loads((reference/"config/default.json").read_text())
    if any(config[k]!=value for k,value in prior.STAGE.items()):
        raise ValueError("Upstream window cohort/visit differs")
    index = prior.rows(dataset/"cgm/cgm.parquet",KEY+["connection_id","cgm_time_series"])
    index = index.loc[index.participant_id.isin(candidate.index)].dropna(
        subset=["connection_id","cgm_time_series"]).drop_duplicates()
    groups = dict(tuple(index.groupby("participant_id")))
    food = prior.rows(dataset/"diet_logging/diet_logging_events.parquet",KEY+["collection_timestamp","food_id","weight_g"]+prior.NUTRIENTS)
    food = food.loc[food.participant_id.isin(groups)].drop_duplicates(
        KEY+["collection_timestamp","food_id","weight_g"]+prior.NUTRIENTS)
    jobs = ((pid,groups[pid],rows) for pid,rows in food.groupby("participant_id",sort=True))
    worker = partial(prior.link_person,root=dataset,cfg=config,cgm=cgm)
    status = Counter()
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,(meals,counts) in enumerate(pool.map(worker,jobs),1):
            rows.extend(meals)
            status.update(counts)
            if i%200==0:
                print("OUTSIDE_MEAL_LINK",i,len(rows),flush=True)
    if not rows:
        raise ValueError("No candidates met the locked meal quality rules")
    frame = pd.DataFrame(rows).join(candidate,on="participant_id",how="inner",validate="many_to_one")
    cutoffs = frame.groupby("participant_id").day.min()
    clinical = prior.read_clinical(prior.load_clinical(dataset),cutoffs,audit)
    frame = frame.join(clinical,on="participant_id",how="left",validate="many_to_one")
    frame["known_prior_stool"] = frame.sample_day.lt(frame.trace_start_day)
    frame["meal_row"] = np.arange(len(frame))
    personal = frame.drop_duplicates("participant_id")
    audit.update(people=len(personal),households=int(frame.split_unit_id.nunique()),meals=len(frame),
                 known_sample_dates=int(personal.sample_day.notna().sum()),
                 sample_before_cgm=int(personal.known_prior_stool.sum()),
                 sample_after_cgm=int(personal.sample_day.gt(personal.trace_end_day).sum()),
                 meal_quality=dict(status))
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project","dataset","reference","scratch","audit"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--history",action="append",type=Path,default=[])
    parser.add_argument("--workers",type=int,default=16)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True,exist_ok=True)
    features = args.scratch/"features.parquet"
    labels = args.scratch/"labels.parquet"
    if any(p.exists() for p in (features,labels,args.audit)):
        raise FileExistsError("Choose a new test assembly directory")
    audit = {}
    candidate = eligibility(args.project,args.dataset,args.history,audit)
    print("OUTSIDE_ELIGIBILITY",len(candidate),audit["after_frozen_family_exclusion"],flush=True)
    frame = reconstruct(args.dataset,candidate,args.reference,args.workers,audit)
    frame[IDENTITY+OUTCOMES].to_parquet(labels,index=False)
    # The meal-start glucose is a predictor for net response. Freeze never loads it for premeal prediction.
    frame.drop(columns=["net_mean","day","sample_day","trace_start_day","trace_end_day"]).to_parquet(features,index=False)
    audit["private_sha256"] = {"features":digest(features),"labels":digest(labels)}
    save_json(args.audit,audit)
    print("OUTSIDE_BUILD_COMPLETE",audit["people"],audit["households"],audit["meals"],flush=True)


if __name__=="__main__":
    main()
