"""Sensitivity analysis of dietary modification on nonoverlapping same-sensor day changes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import fit_nextday as fit
import score_nextday as daily_score
from prepare_nextday import (CGM_VALUE,CHOICES,DAY,FAMILY,HELD,HERE,PID,main_effect,
                             prior,read_days,signed_sources,source,source_check)

KEY = [PID,DAY,"connection_id"]


def pairs(path, days):
    # Every previous day is outside the outcome set by parity. Repeated nonoverlapping pairs per person.
    available = read_days(path,["connection_id"],days[PID].unique())
    eligible = pd.MultiIndex.from_frame(available[KEY])
    predecessor = days[KEY].assign(day=days.day-pd.Timedelta(days=1))
    match = pd.MultiIndex.from_frame(predecessor).isin(eligible)
    d = days.loc[match & days.sensor_day.mod(2).eq(1)].copy()
    d = d.loc[d.groupby(PID)[DAY].transform("size").ge(2)].reset_index(drop=True)
    starts = d[KEY].assign(day=d.day-pd.Timedelta(days=1))
    if pd.MultiIndex.from_frame(starts).isin(pd.MultiIndex.from_frame(d[KEY])).any():
        raise ValueError("A prior day reappeared as an outcome in another pair")
    return d


def known_change(path, design):
    raw = read_days(path,["connection_id",CGM_VALUE],design[PID].unique())
    if raw.duplicated(KEY).any():
        raise ValueError("The W14 visit file contains a duplicate quality-controlled day")
    first = raw.rename(columns={CGM_VALUE:"prev_value"}).assign(day=raw.day+pd.Timedelta(days=1))
    a = design.merge(raw,on=KEY,how="left",validate="many_to_one")
    a = a.merge(first,on=KEY,how="left",validate="many_to_one")
    if not np.isfinite(a[[CGM_VALUE,"prev_value"]]).all().all():
        raise ValueError("A matched CGM day or yesterday value is unavailable")
    return a.assign(**{CGM_VALUE:a[CGM_VALUE]-a.prev_value}).drop(columns="prev_value")


def freeze(args):
    receipt = args.day_features/"feature_lock.json"
    day_input = args.day_features/"daily_features_TRE_ONLY.parquet"
    metadata = json.loads(receipt.read_bytes())
    paths,shas = signed_sources(args.project)
    if (prior.digest(day_input)!=metadata["features_sha256"] or shas!=metadata["source_sha256"]
            or prior.digest(args.cache)!=metadata["meal_cache_sha256"]
            or prior.digest(args.discovery_context/"context_TRE_ONLY.parquet")!=metadata["context_sha256"]):
        raise ValueError("Inputs for the semiblind paired sensitivity run changed")
    design = pairs(paths["cgm"],pd.read_parquet(day_input))
    early = known_change(paths["cgm"],design.loc[design.role.eq("early")])
    hold = design.loc[design.role.ne("early")]
    day = pd.concat([early,hold],ignore_index=True)
    if not day.loc[day.role.ne("early"),CGM_VALUE].isna().all():
        raise ValueError("Some sensitivity holdout labels would be visible to fitting")
    coverage = day.groupby("role").agg(people=(PID,"nunique"),families=(FAMILY,"nunique"),
                                       pairs=(DAY,"size")).to_dict("index")
    if set(coverage)!={"early",*HELD} or min(x["families"] for x in coverage.values())<50:
        raise ValueError(f"The matched days lack sufficient role coverage: {coverage}")

    meals,w20,_,rc = source.combined_inputs(args)
    if rc["feature_sha256"]!=metadata["w20_features_sha256"]:
        raise ValueError("The meal calibration feature cohort changed")
    people = main_effect.get_people(meals)
    matrices,taxa,_,_=prior.verify_and_load(args.project,people,prior.digest)
    early_meals = meals.loc[meals.role.eq("early")].copy()
    scale = {key:.25 for key in CHOICES}
    previous = args.prior_micro/"predictions_TRE_ONLY.parquet"
    if prior.digest(previous)!=main_effect.PRIOR_PREDICTION_SHA:
        raise ValueError("Frozen original meal scores changed")
    reference = pd.read_parquet(previous,columns=prior.IDENTITY+[prior.BASE,prior.MAIN])
    pd.testing.assert_frame_equal(w20[prior.IDENTITY],reference[prior.IDENTITY])
    encoded = fit.microbial(meals,people,matrices,taxa,args.project,early_meals[PID],reference)
    train = day.role.eq("early").to_numpy(bool)
    forecasts = fit.estimates(day,people,encoded,train,~train,scale)
    preds = pd.concat([frame.drop(columns=CGM_VALUE).assign(model=key) for key,frame in forecasts.items()],ignore_index=True)
    pred_file = args.work/"paired_predictions_TRE_ONLY.parquet"
    preds.to_parquet(pred_file,index=False)
    prior.write_json(args.work/"paired_prediction_lock.json",dict(
        coverage=coverage,model_scales=scale,cgm_sha256=shas["cgm"],
        code_sha256=prior.digest(Path(__file__)),model_code_sha256=prior.digest(Path(fit.__file__)),
        prediction_sha256=prior.digest(pred_file),held_outcomes_read=False,
        descriptive_sensitivity_after_daily_readout=True))
    print("SENSOR_CHANGE_FROZEN",coverage,flush=True)


def outcomes_and_metrics(path,group):
    ids = group[[PID,DAY,"connection_id"]].drop_duplicates()
    inferred = known_change(path,ids)
    joined = group.merge(inferred,on=KEY,how="left",validate="many_to_one")
    met = daily_score.archived_metrics.metrics(joined.rename(columns={CGM_VALUE:daily_score.archived_metrics.Y}))
    step = joined.loc[joined.model.eq("prior_static_score")]
    w = prior.ref.weight(step)
    w /= w.sum()
    y = step[CGM_VALUE].to_numpy(float)
    p = step[fit.MICRO].to_numpy(float)
    return dict(models=met,mean_change=float(w@y),mean_prediction_error_change=float(w@(y-p)),
                mae_change_with_model=float(w@abs(y-p)),mae_if_glucose_unchanged=float(w@abs(y)))


def score(args):
    lock = json.loads((args.work/"paired_prediction_lock.json").read_bytes())
    p = args.work/"paired_predictions_TRE_ONLY.parquet"
    paths,shas = signed_sources(args.project)
    if (prior.digest(p)!=lock["prediction_sha256"] or shas["cgm"]!=lock["cgm_sha256"]
            or prior.digest(Path(__file__))!=lock["code_sha256"]
            or prior.digest(Path(fit.__file__))!=lock["model_code_sha256"]):
        raise ValueError("The frozen change outcome or paired predictions changed")
    forecasts = pd.read_parquet(p)
    result = {role:outcomes_and_metrics(paths["cgm"],d) for role,d in forecasts.groupby("role")}
    prior.write_json(args.output,dict(lock=lock,roles=result,point_order=["point","simultaneous_95_lower","simultaneous_95_upper"]))
    print("SENSOR_CHANGE_COMPLETE",len(forecasts),flush=True)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","score"))
    for key in ("project","day-features","cache","features","validated","discovery-context","prior-micro","work","output"):
        parser.add_argument("--"+key,type=Path)
    args = parser.parse_args()
    key = (("day_features","cache","features","validated","discovery_context","prior_micro") if args.stage=="freeze"
           else ("output",))+("project","work")
    if any(getattr(args,name) is None for name in key):
        parser.error("A required input path is missing")
    if args.work.resolve().is_relative_to(HERE.parents[1]):
        parser.error("Pair-level forecasts must remain private")
    source_check()
    if args.stage=="freeze":
        args.work.mkdir(mode=0o700,parents=True,exist_ok=False)
        freeze(args)
    else:
        if args.output.exists():
            parser.error("Choose a new aggregate destination")
        score(args)


if __name__=="__main__":
    run()
