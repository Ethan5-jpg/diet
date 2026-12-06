"""Adapt on five past diary days and evaluate later meals without reusing calibration outcomes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
import pandas as pd

import fit_function as fit
from function_sources import DAY,FAMILY,KEY,PID,Y,prior,project,source_check
from score_lag import metrics
import prepare_reserved as reserve
from prepare_meals import ZONE

WINDOW = 5
MODELS = ("before_personal_calibration","personal_prior_model","personal_with_function")
START = "start_utc"


def time_split(d):
    starts = d.groupby(PID)[DAY].transform("min")
    cutoff = starts+pd.Timedelta(days=WINDOW)
    epoch = cutoff.dt.tz_localize(ZONE).dt.tz_convert("UTC").dt.as_unit("ns").astype("int64")//10**9
    clock = d[START].to_numpy(float)
    past = clock+7200<=epoch.to_numpy()
    future = clock>=epoch.to_numpy()
    past_days = d.loc[past].groupby(PID)[DAY].nunique()
    later_days = d.loc[future].groupby(PID)[DAY].nunique()
    past_meals = d.loc[past].groupby(PID).size()
    later_meals = d.loc[future].groupby(PID).size()
    viable = (d[PID].map(past_days).ge(2)&d[PID].map(later_days).ge(2)
              &d[PID].map(past_meals).ge(4)&d[PID].map(later_meals).ge(3)).to_numpy(bool)
    return past&viable,future&viable,cutoff


def read_labels(args,rows):
    baseline_fields = ["baseline_glucose","pre_slope_per_min"]
    archived = pd.read_parquet(args.features/"reserved_features_TRE_ONLY.parquet",
                               columns=prior.IDENTITY+baseline_fields)
    rows = rows[prior.IDENTITY].merge(archived,on=prior.IDENTITY,how="left",validate="one_to_one")
    if not np.isfinite(rows[baseline_fields].to_numpy(float)).all():
        raise ValueError("A frozen meal is missing its original premeal glucose features")
    cfg,cgm = reserve.read_config()
    index = dict(tuple(reserve.index_for(args.dataset,rows[PID].unique()).groupby(PID)))
    jobs = ((pid,index[pid],d) for pid,d in rows.groupby(PID))
    result = pd.Series(np.nan,index=rows.index)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        reader = partial(reserve.labels,dataset=args.dataset,config=cfg,cgm=cgm)
        for j,lab in enumerate(pool.map(reader,jobs),1):
            result.loc[lab.index] = lab.to_numpy(float)
            if j%400==0:
                print("FORECAST_MEAL_REPLAY",j,flush=True)
    if not np.isfinite(result).all():
        raise ValueError("An original isolated meal could not be scored")
    return result


def scores(past,future,cols):
    train = past.carb.to_numpy(float)
    levels = np.median(train)
    a = np.column_stack([np.ones(len(past)),np.clip((train-levels)/20,-3,3)])
    b = np.column_stack([np.ones(len(future)),np.clip((future.carb.to_numpy()-levels)/20,-3,3)])
    # Both forecasts receive the same prior meals, model dimension and shrinkage.
    bayes = np.linalg.solve(a.T@a+np.diag([8.,12.]),a.T@(past[Y].to_numpy()[:,None]-past[cols].to_numpy(float)))
    return future[cols].to_numpy(float)+b@bayes


def dates(args,frame):
    field = ["site","abundance_calendar_date","linked_index_calendar_date","date_conflict_between_linked_sources"]
    a = project(args.project/"analysis/shared/sample_registry_TRE_ONLY.parquet",KEY+field,frame[PID].unique())
    stamp = a.abundance_calendar_date.fillna(a.linked_index_calendar_date)
    a["sample"] = pd.to_datetime(stamp,errors="raise").dt.normalize().where(
        ~a.date_conflict_between_linked_sources.fillna(False).astype(bool))
    wide = a.pivot(index=PID,columns="site",values="sample").reset_index()
    z = frame.merge(wide,on=PID,how="left",validate="many_to_one")
    delta = np.column_stack([(z.cutoff-z[site]).dt.days.to_numpy(float) for site in ("oral","gut")])
    return z.assign(both_before=np.all(delta>0,axis=1),both_before_7=np.all((delta>0)&(delta<=7),axis=1),
                    both_within_7=np.all(abs(delta)<=7,axis=1)).drop(columns=["oral","gut"])


def freeze(args):
    parent = json.loads((args.function_work/"prediction_lock.json").read_bytes())
    prev = args.function_work/"function_predictions_TRE_ONLY.parquet"
    features = args.features/"reserved_features_TRE_ONLY.parquet"
    signature = json.loads((args.features/"features_receipt.json").read_bytes())
    if (prior.digest(prev)!=parent["prediction_sha256"] or prior.digest(features)!=parent["w20_features_sha256"]
            or signature["meal_code_sha256"]!=prior.digest(prior.REFERENCE/"hppmeal/cgm.py")
            or signature["meal_config_sha256"]!=prior.digest(prior.REFERENCE/"config/default.json")):
        raise ValueError("The locked function comparison or meal definition changed")
    d = pd.read_parquet(prev)
    d = d.loc[d.model.eq(fit.PRIMARY)].drop(columns="model")
    known = pd.read_parquet(features,columns=prior.IDENTITY+[DAY,"carb"])
    d = d.merge(known,on=prior.IDENTITY,how="left",validate="one_to_one")
    if d[[DAY,"carb"]].isna().any().any():
        raise ValueError("An original meal predictor cannot be located")
    use,later,bin_day = time_split(d)
    d["cutoff"] = bin_day
    hist = d.loc[use].copy()
    fut = d.loc[later].copy()
    if fut[FAMILY].nunique()<100:
        raise ValueError("Fewer than 100 families have separated personal history and evaluation")
    hist[Y] = read_labels(args,hist).to_numpy()
    sets = dict(tuple(hist.groupby(PID)))
    corrected = []
    for pid,x in fut.groupby(PID,sort=False):
        proposed = scores(sets[pid],x,[fit.HOST,fit.MICRO])
        corrected.append(x.assign(personal_ref=proposed[:,0],personal_func=proposed[:,1]))
    scored = dates(args,pd.concat(corrected,ignore_index=True))
    if not (scored[DAY]>=scored.cutoff).all() or set(prior.IDENTITY)-set(scored):
        raise ValueError("A future prediction encodes a past meal")
    base = scored[fit.HOST]
    arrays = ((scored[fit.HOST],scored[fit.MICRO]),(base,scored.personal_ref),(scored.personal_ref,scored.personal_func))
    path = args.work/"personal_forecasts_TRE_ONLY.parquet"
    pd.concat([scored.assign(model=name,**{fit.BASE:base,fit.HOST:r,fit.MICRO:p})
               for name,(r,p) in zip(MODELS,arrays)],ignore_index=True).to_parquet(path,index=False)
    prior.write_json(args.work/"personal_lock.json",dict(code_sha256=prior.digest(Path(__file__)),
        predictions_sha256=prior.digest(path),parent_sha256=parent["prediction_sha256"],
        feature_receipt_sha256=prior.digest(args.features/"features_receipt.json"),
        feature_sha256=parent["w20_features_sha256"],
        history_meals=len(hist),future_meals=len(fut),future_households=int(fut[FAMILY].nunique()),
        future_outcomes_opened=False))
    print("PERSONAL_FUTURE_FROZEN",len(hist),len(fut),fut[FAMILY].nunique(),flush=True)


def score(args):
    f = args.work/"personal_forecasts_TRE_ONLY.parquet"
    lock = json.loads((args.work/"personal_lock.json").read_bytes())
    receipt = args.features/"features_receipt.json"
    signature = json.loads(receipt.read_bytes())
    if (prior.digest(f)!=lock["predictions_sha256"] or prior.digest(Path(__file__))!=lock["code_sha256"]
            or prior.digest(receipt)!=lock["feature_receipt_sha256"]
            or prior.digest(args.features/"reserved_features_TRE_ONLY.parquet")!=lock["feature_sha256"]
            or signature["meal_code_sha256"]!=prior.digest(prior.REFERENCE/"hppmeal/cgm.py")
            or signature["meal_config_sha256"]!=prior.digest(prior.REFERENCE/"config/default.json")):
        raise ValueError("The frozen personal forecast changed")
    d = pd.read_parquet(f)
    rows = d.drop_duplicates(prior.IDENTITY)
    y = rows[prior.IDENTITY].assign(**{Y:read_labels(args,rows).to_numpy()})
    d = d.merge(y,on=prior.IDENTITY,how="left",validate="many_to_one")
    d["day"] = d[START]
    panels = {"all":np.ones(len(d),bool),"both_before":d.both_before,
              "both_before_7":d.both_before_7,"both_within_7_retrospective":d.both_within_7}
    out = {}
    for name,mask in panels.items():
        a = d.loc[mask]
        desc = a.loc[a.model.eq(MODELS[0])]
        families = int(desc[FAMILY].nunique())
        out[name] = dict(people=int(desc[PID].nunique()),families=families,meals=len(desc),
                         scores=metrics(a) if families>=100 else None)
    prior.write_json(args.output,dict(lock=lock,results=out))
    print("PERSONAL_FUTURE_SCORE_COMPLETE",len(d),flush=True)


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","score"))
    for name in ("project","function-work","work","dataset","features","output"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--workers",type=int,default=14)
    args = p.parse_args()
    need = ("project","function_work","work","dataset","features") if args.stage=="freeze" else ("dataset","work","features","output")
    if any(getattr(args,name) is None for name in need) or args.work.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        p.error("Choose complete inputs and a private work directory")
    source_check()
    if args.stage=="freeze":
        args.work.mkdir(parents=True,mode=0o700,exist_ok=False)
        freeze(args)
    else:
        if args.output.exists():
            p.error("Use a fresh aggregate destination")
        score(args)


if __name__=="__main__":
    run()
