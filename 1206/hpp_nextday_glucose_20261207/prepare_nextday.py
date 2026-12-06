"""Construct next-day CGM design from qualified prior dietary dates, with blind outcomes."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
PREV = HERE.parent/"hpp_meal_lagged_food_20261206"
sys.path.insert(0,str(PREV))
import prepare_sources as source

PID,FAMILY,DAY,IDS,Y = source.PID,source.FAMILY,source.DAY,source.IDS,source.Y
prior,main_effect = source.prior,source.main_effect
FOOD_KEYS = ("UPF_lower_pp","UPF_upper_pp","energy_kcal")
CGM_VALUE = "glucose_mean_mg_dL"
CGM_RESOURCE = "cgm_visit_qualified_daily_TRE_ONLY.parquet"
HISTORY = ("total_3","wholegrain_3","legumes_3","carbohydrate_3","fat_3","log_energy_3",
           "upf_lower","upf_upper","upf_width")
CHOICES = ("fiber","carbohydrate","upf_lower","upf_upper")
HELD = ("w20","calendar")
PREV_SHAS = {
    "prepare_sources.py":"bda5c79867999833ab5099ba1d73152df27fddc4bcef32ade28dbcb4b49412b5",
    "fit_lag.py":"243bc30000f885388e6f3e56fa2a7869763ed0240bb1fb93be40fab22b5d985f",
    "score_lag.py":"f370d90ca09357cf6d47bf1a33d04dadfceee2b426261aa972e2179efd104fe0",
}


def source_check():
    main_effect.assert_sources()
    if any(prior.digest(PREV/name)!=value for name,value in PREV_SHAS.items()):
        raise ValueError("Archived HPP model or window definition changed")


def signed_sources(project):
    qc = project/"data_qc/w14_eligibility_20261029"
    food = json.loads((qc/"preflight_TRE_ONLY.json").read_bytes())["inputs"]["food_daily"]
    manifests = json.loads((qc/"final_artifact_manifest.json").read_bytes())
    cgm_path = project/"analysis/shared"/CGM_RESOURCE
    cgm = [r for r in manifests if r["path"]==str(cgm_path)]
    if not cgm:
        cgm_path = qc/CGM_RESOURCE
        cgm = [r for r in json.loads((qc/"cgm_visit_artifact_manifest.json").read_bytes())
               if r["path"]==str(cgm_path)]
    if len(cgm)!=1:
        raise ValueError("The independently validated CGM day source could not be identified")
    paths = dict(food=Path(food["path"]),cgm=cgm_path)
    expected = dict(food=food["sha256"],cgm=cgm[0]["sha256"])
    if any(prior.digest(path)!=expected[key] for key,path in paths.items()):
        raise ValueError("A W14 source fingerprint no longer matches")
    return paths,expected


def read_days(path, columns, people):
    f = source.FLAGS+[(PID,"in",list(map(int,people)))]
    a = pq.read_table(path,columns=[PID,"date"]+columns,filters=f).to_pandas(ignore_metadata=True)
    return a.assign(day=pd.to_datetime(a.date,errors="raise").dt.normalize()).drop(columns="date")


def roles(meals):
    d = meals[[PID,FAMILY,"role"]].drop_duplicates().copy()
    if not d[PID].is_unique or d.groupby(FAMILY).role.nunique().max()!=1:
        raise ValueError("Households and people must be exclusive across all roles")
    first = meals.groupby(PID)[DAY].min()
    return d.assign(first_meal=d[PID].map(first))


def eligible_cgm_days(path, roster):
    fields = ["connection_id","cgm_day_eligible","point_qc_verified","coverage_fraction"]
    a = read_days(path,fields,roster[PID])
    if (a.duplicated(IDS).any() or a.groupby(PID).connection_id.nunique().ne(1).any()
            or not (a.cgm_day_eligible & a.point_qc_verified & a.coverage_fraction.ge(.8)).all()):
        raise ValueError("W14 outcomes must use quality-verified days on the one locked visit connection")
    a["sensor_day"] = (a.day-a.groupby(PID).day.transform("min")).dt.days
    d = a.merge(roster,on=PID,validate="many_to_one")
    cutoff = pd.Timestamp("2021-11-19")
    admissible = (d.role.ne("early") | d.day.lt(cutoff))&(d.role.ne("calendar") | d.day.ge(cutoff))
    d = d.loc[admissible & d.day.ge(d.first_meal)]
    return d.drop(columns=["first_meal","cgm_day_eligible","point_qc_verified","coverage_fraction"]).reset_index(drop=True)


def upf_history(days, food):
    f = food.loc[food.primary_day.eq(True) & food.energy_eligible.eq(True)].copy()
    f = f.loc[f[list(FOOD_KEYS)].notna().all(axis=1) & f.energy_kcal.gt(0)]
    if f.duplicated(IDS).any() or not (f.UPF_lower_pp.ge(0)&f.UPF_upper_pp.le(100+1e-7)
                                     &f.UPF_upper_pp.ge(f.UPF_lower_pp)).all():
        raise ValueError("W14 UPF bounds must be ordered and use unique energy-eligible days")
    t = f.set_index(IDS)[list(FOOD_KEYS)].to_numpy(dtype=float,copy=True)
    t[:,:2] *= t[:,[2]]
    values = pd.DataFrame(t,index=pd.MultiIndex.from_frame(f[IDS]))
    blocks = [values.reindex(pd.MultiIndex.from_arrays(
        [days[PID],days.day-pd.Timedelta(days=k)],names=IDS)).to_numpy(float) for k in (1,2,3)]
    a = np.sum(blocks,axis=0)
    return pd.DataFrame(dict(upf_lower=a[:,0]/a[:,2],upf_upper=a[:,1]/a[:,2],
                             upf_width=(a[:,1]-a[:,0])/a[:,2]),index=days.index)


def prepare(args):
    d,_,_,receipt = source.combined_inputs(args)
    registry = roles(d)
    paths,hashes = signed_sources(args.project)
    eligible = eligible_cgm_days(paths["cgm"],registry)
    events,fields = source.read_food(args.dataset,registry[PID])
    q,_ = source.quality_days(args.project,registry[PID])
    history = source.lagged_intake(source.daily_nutrients(events,q),eligible)
    food = read_days(paths["food"],["primary_day","energy_eligible"]+list(FOOD_KEYS),registry[PID])
    design = pd.concat([history,upf_history(history,food)],axis=1)
    design = design.loc[design.complete_3 & design[list(HISTORY)].notna().all(axis=1)].copy()
    # Require repeated outcome days for the within-person comparison.
    design = design.loc[design.groupby(PID)[PID].transform("size").ge(2),[
        PID,FAMILY,DAY,"connection_id","sensor_day","role",*HISTORY]].reset_index(drop=True)
    full = design.groupby("role").agg(people=(PID,"nunique"),families=(FAMILY,"nunique"),days=(DAY,"size"))
    if set(full.index)!={"early",*HELD}:
        raise ValueError("A household role lost its assessment support")
    early = design.loc[design.role.eq("early"),[PID,DAY,"connection_id"]]
    raw = read_days(paths["cgm"],["connection_id",CGM_VALUE],early[PID].unique())
    target = early.merge(raw,on=[PID,DAY,"connection_id"],how="left",validate="one_to_one")
    if not np.isfinite(target[CGM_VALUE]).all() or set(target[PID])&set(design.loc[design.role.ne("early"),PID]):
        raise ValueError("A validation outcome was returned in the training projection")
    f = args.work/"daily_features_TRE_ONLY.parquet"
    t = args.work/"early_daily_outcomes_TRE_ONLY.parquet"
    design.to_parquet(f,index=False)
    target.to_parquet(t,index=False)
    info = dict(
        features_sha256=prior.digest(f),training_outcomes_sha256=prior.digest(t),
        prepare_sha256=prior.digest(Path(__file__)),meal_cache_sha256=prior.digest(args.cache),
        context_sha256=prior.digest(args.discovery_context/"context_TRE_ONLY.parquet"),
        w20_features_sha256=receipt["feature_sha256"],source_sha256=hashes,
        days_by_role=full.to_dict("index"),outcomes_opened_for_roles=["early"],
        upf_interval_width_median_pp={role:float(v.upf_width.median()) for role,v in design.groupby("role")},
        dates_rule="D-1, D-2 and D-3, full qualified local food days, no outcome-day food",
        endpoint="W14 verified daily glucose mean (mg/dL) of the selected visit CGM sensor",
    )
    prior.write_json(args.work/"feature_lock.json",info)
    print("NEXTDAY_FEATURES_LOCKED",len(design),flush=True)


def run():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset","project","cache","features","validated","discovery-context","work"):
        p.add_argument("--"+key,type=Path,required=True)
    args = p.parse_args()
    if args.work.resolve().is_relative_to(HERE.parents[1]):
        p.error("Private outcomes and feature rows cannot be kept in the shared study")
    args.work.mkdir(parents=True,mode=0o700,exist_ok=False)
    source_check()
    prepare(args)


if __name__=="__main__":
    run()
