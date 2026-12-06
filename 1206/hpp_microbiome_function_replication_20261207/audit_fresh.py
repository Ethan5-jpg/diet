"""Outcome-blind meal support audit in families outside two prior HPP validation panels."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path

import pandas as pd

from function_sources import FAMILY,KEY,PID,prior,source_check,project
import prepare_reserved as meals


def candidate_families(args):
    root = args.project
    path = root/"collaborator_handoff_20261102_v1/inputs/discovery_v2/roles_v2_full_TRE_ONLY.parquet"
    roles = json.loads((root/"config/w20_simplified_20261101_v2/active_execution.json").read_bytes())
    if prior.digest(path)!=roles["roles_sha256"]:
        raise ValueError("Registered household roles changed")
    d = pd.read_parquet(path,columns=[PID,FAMILY,"final_role"])
    reserved = d.loc[d.final_role.eq("confirmation_reserved")]
    signed = json.loads((args.features/"features_receipt.json").read_bytes())
    package = args.features/"reserved_features_TRE_ONLY.parquet"
    if prior.digest(package)!=signed["feature_sha256"]:
        raise ValueError("The previous reserved meal panel changed")
    previous = pd.read_parquet(package,columns=[FAMILY])
    daily = project(root/"analysis/shared/food_cgm_common_daily_TRE_ONLY.parquet",
                    KEY+["energy_eligible","fiber_eligible","cgm_day_eligible","point_qc_verified"],reserved[PID])
    kept = daily.energy_eligible & daily.fiber_eligible & daily.cgm_day_eligible & daily.point_qc_verified
    day_counts = daily.loc[kept].groupby(PID).size()
    excluded = set(previous[FAMILY])|set(reserved.loc[reserved[PID].map(day_counts).ge(3),FAMILY])
    return reserved.loc[~reserved[FAMILY].isin(excluded),[PID,FAMILY]]


def examine(job,dataset,config,cgm):
    pid,index,events = job
    con = meals.connections_for(index,dataset,config["cgm"],cgm)
    clocks, days = set(), set()
    n = 0
    for start,_,_ in meals.old.episodes(events,config["meal"]):
        info = meals.masked_window(con,start,config["cgm"],cgm)
        if not info["cgm_valid"]:
            continue
        n += 1
        day = pd.Timestamp(start,unit="s",tz="UTC").tz_convert(meals.old.ZONE).date()
        days.add(day)
        clocks.add(info["connection_id"])
    return pid,n,len(days),len(clocks)


def audit(args):
    p = candidate_families(args)
    index = meals.index_for(args.dataset,p[PID])
    indexed = dict(tuple(index.groupby(PID)))
    cols = KEY+["collection_timestamp","food_id","weight_g"]+meals.old.NUTRIENTS
    events = project(args.dataset/"diet_logging/diet_logging_events.parquet",cols,p[PID]).dropna(
        subset="collection_timestamp").drop_duplicates(cols)
    cfg,cgm = meals.read_config()
    jobs = ((pid,indexed[pid],group) for pid,group in events.groupby(PID,sort=False) if pid in indexed)
    with ThreadPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(partial(examine,dataset=args.dataset,config=cfg,cgm=cgm),jobs))
    status = pd.DataFrame(rows,columns=[PID,"meals","days","connections"])
    status = p.merge(status,on=PID,how="left",validate="one_to_one")
    meters = {}
    for name,mask in (("at_least_two_same_trace",status.meals.ge(2)&status.connections.eq(1)),
                      ("at_least_three_meals_two_days",status.meals.ge(3)&status.days.ge(2)&status.connections.eq(1)),
                      ("original_five_meals_three_days",status.meals.ge(5)&status.days.ge(3)&status.connections.eq(1))):
        keep = status.loc[mask]
        meters[name] = dict(people=len(keep),families=int(keep[FAMILY].nunique()),meals=int(keep.meals.sum()))
    prior.write_json(args.output,dict(candidate_people=len(p),candidate_families=int(p[FAMILY].nunique()),
         cgm_index_people=len(indexed),food_log_people=int(events[PID].nunique()),eligible=meters,
         scoring_started=False,postmeal_magnitudes_used=False))
    print("NOVEL_SUPPORT",len(p),p[FAMILY].nunique(),len(indexed),events[PID].nunique(),meters,flush=True)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("project","features","dataset","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path")
    source_check()
    prior.verify_reference()
    audit(args)


if __name__=="__main__":
    run()
