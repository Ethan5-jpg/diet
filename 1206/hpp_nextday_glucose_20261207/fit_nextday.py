"""Freeze a next-day CGM forecasting and dietary modification comparison."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_nextday import (CGM_VALUE,CHOICES,DAY,FAMILY,HERE,HISTORY,PID,
                             main_effect,prior,source,source_check)
import fit_lag as lag

BASE,HOST,MICRO = lag.BASE,lag.HOST,lag.MICRO
SCALE = (.25,.5,1.)
MIN_GAIN = .02
DOSAGE = dict(zip(CHOICES,("total_3","carbohydrate_3","upf_lower","upf_upper")))
MODELS = ("prior_static_score","additional_static_profiles")+CHOICES


def microbial(meals, full_people, matrices, taxa, project, fit_people, old_scores=None):
    train = meals[PID].isin(fit_people).to_numpy(bool)
    train_people = full_people[PID].isin(fit_people).to_numpy(bool)
    _,_,pcs,support,_ = main_effect.substrate(project,full_people,train_people,matrices,taxa)
    base,ctx,host,row = lag.meal_baseline(meals,train,full_people,pcs,support)
    w = np.sqrt(prior.ref.weight(meals)/train_people.sum())
    coef = np.linalg.lstsq(ctx[train]*w[train,None],
                           meals.loc[train,source.Y].to_numpy(float)*w[train],rcond=None)[0]
    context = ctx@coef
    delta = base-context
    if old_scores is not None:
        np.testing.assert_allclose(base[meals.role.eq("w20")],old_scores[prior.MAIN],atol=1e-8,rtol=0)
        np.testing.assert_allclose(context[meals.role.eq("w20")],old_scores[prior.BASE],atol=1e-8,rtol=0)
    first = np.flatnonzero(~meals[PID].duplicated())
    z = delta[first]
    np.testing.assert_allclose(z[row],delta,rtol=0,atol=1e-8)
    return z,host,pcs,support


def standardize(x,train):
    return lag.norm(np.asarray(x,float),train)


def estimates(day,people,inputs,train,test,scales):
    score,host,pcs,support = inputs
    idx = pd.Index(people[PID]).get_indexer(day[PID])
    if (idx<0).any():
        raise ValueError("CGM day cannot be linked to the locked visit")
    y = day[CGM_VALUE].to_numpy(float)
    x_hist = standardize(day[list(HISTORY)].to_numpy(float),train)
    hist_pos = {key:i for i,key in enumerate(HISTORY)}
    h = host[idx]
    daynum = standardize(day[["sensor_day"]],train)[:,0]
    weekend = day.day.dt.dayofweek.ge(5).to_numpy(float)
    compositional = [hist_pos[k] for k in HISTORY if k!="upf_upper"]
    diary = x_hist[:,compositional]
    clinical = np.column_stack([h,daynum,daynum**2,weekend,diary])
    weights = np.sqrt(prior.ref.weight(day.loc[train])/day.loc[train,PID].nunique())
    a = clinical[train]*weights[:,None]
    beta = np.linalg.lstsq(a,y[train]*weights,rcond=.01)[0]
    base = clinical@beta
    old_static = score[idx,None]
    prior_microbial = base+lag.partial_fit(day,y-base,old_static,h,train,0.,.04)
    protected = np.column_stack([clinical,old_static])
    full_static = prior_microbial+lag.partial_fit(day,y-prior_microbial,pcs[idx],np.column_stack([h,old_static]),
                                                 train&support[idx],0.,.08)
    np.testing.assert_allclose(lag.person_center((full_static-base)[:,None],day),0.,atol=1e-10,rtol=0)
    identifiers = [PID,FAMILY,DAY,"connection_id","role",CGM_VALUE]
    result = {name:day.loc[test,identifiers].assign(**{BASE:b[test],HOST:b[test],MICRO:p[test]})
              for name,b,p in (("prior_static_score",base,prior_microbial),
                               ("additional_static_profiles",prior_microbial,full_static))}
    age,_,bmi,a1c = h[:,1:5].T
    response_host = np.column_stack([h[:,1:],age**2,bmi**2,a1c**2,age*bmi,age*a1c,bmi*a1c])
    for model,key in DOSAGE.items():
        exposure = x_hist[:,hist_pos[key]]
        clinical_dose = np.column_stack([exposure**2,exposure[:,None]*response_host])
        shared = prior_microbial+lag.partial_fit(day,y-prior_microbial,clinical_dose,protected,train,.65,.18)
        product = exposure[:,None]*pcs[idx]
        modifier = lag.partial_fit(day,y-shared,product,np.column_stack([protected,clinical_dose,pcs[idx]]),
                                   train&support[idx],.80,.35)
        modifier[~support[idx]] = 0.
        adjustment = modifier if scales is None else shared+scales[model]*modifier
        result[model] = day.loc[test,identifiers].assign(
            **{BASE:prior_microbial[test],HOST:shared[test],MICRO:adjustment[test]})
    return result


def development(meals,early,people,matrices,taxa,project):
    records = []
    folds = list(lag.windows(meals))
    ends = [pd.Timestamp(day) for _,_,day in folds[1:]]+[pd.Timestamp("2021-11-19")]
    for (fit_meal,test_meal,start),end in zip(folds,ends):
        left = pd.Timestamp(start)
        family_train = meals.loc[fit_meal,FAMILY]
        family_valid = meals.loc[test_meal,FAMILY]
        train = early[FAMILY].isin(family_train).to_numpy(bool)&early.day.lt(left).to_numpy(bool)
        test = early[FAMILY].isin(family_valid).to_numpy(bool)&early.day.ge(left).to_numpy(bool)&early.day.lt(end).to_numpy(bool)
        keep = np.zeros(len(early),dtype=bool)
        for mask in (train,test):
            repeated = early.loc[mask].groupby(PID)[DAY].transform("size").ge(2)
            mask &= early.index.isin(repeated.index[repeated])
            keep |= mask
        if min(early.loc[train,FAMILY].nunique(),early.loc[test,FAMILY].nunique())<80:
            raise ValueError("A forward window lacks at least 80 households")
        predict = estimates(early.loc[keep].copy(),people,microbial(meals,people,matrices,taxa,project,
                            early.loc[train,PID]),train[keep],test[keep],None)
        comparisons = {name:lag.dev_scores(frame.rename(columns={CGM_VALUE:"target"}),scales=SCALE).tolist()
                       for name,frame in predict.items() if name in CHOICES}
        records.append(dict(first_day=start,families=int(early.loc[test,FAMILY].nunique()),
                            days=int(test.sum()),gain_pp=comparisons))
        print("NEXTDAY_FORWARD",start,int(test.sum()),flush=True)
    result = {}
    for name in CHOICES:
        g = np.array([r["gain_pp"][name] for r in records])
        levels = g.mean(axis=0).min(axis=(0,1))
        wins = (g.min(axis=(1,2))>0).sum(axis=0)
        passes = (wins>=2)&(levels>=MIN_GAIN)
        j = int(np.argmax(np.where(passes,levels,-np.inf) if passes.any() else levels))
        result[name] = dict(scale=SCALE[j],min_mean_pp=float(levels[j]),
                            windows_positive=int(wins[j]),passes=bool(passes[j]))
    ok = [x for x in CHOICES if result[x]["passes"]]
    selected = max(ok,key=lambda i:result[i]["min_mean_pp"]) if ok else None
    return selected,result,records


def lock(args):
    q = json.loads((args.day_features/"feature_lock.json").read_bytes())
    features = args.day_features/"daily_features_TRE_ONLY.parquet"
    labels = args.day_features/"early_daily_outcomes_TRE_ONLY.parquet"
    fields = dict(features_sha256=features,training_outcomes_sha256=labels,
                  prepare_sha256=HERE/"prepare_nextday.py",meal_cache_sha256=args.cache,
                  context_sha256=args.discovery_context/"context_TRE_ONLY.parquet")
    if any(prior.digest(path)!=q[key] for key,path in fields.items()):
        raise ValueError("An input changed before the next-day forecasts were frozen")
    day = pd.read_parquet(features).merge(pd.read_parquet(labels),
                       on=[PID,DAY,"connection_id"],how="left",validate="one_to_one")
    if not day.loc[day.role.ne("early"),CGM_VALUE].isna().all():
        raise ValueError("Labels are visible outside the early families")

    meal,w20,_,receipt = source.combined_inputs(args)
    if receipt["feature_sha256"]!=q["w20_features_sha256"]:
        raise ValueError("The archived meal calibration feature set changed")
    people = main_effect.get_people(meal)
    matrices,taxa,_,hashes = prior.verify_and_load(args.project,people,prior.digest)
    earlier = meal.loc[meal.role.eq("early")].copy()
    early_people = main_effect.get_people(earlier)
    n = len(early_people)
    selected,screen,windows = development(earlier,day.loc[day.role.eq("early")].reset_index(drop=True),
                                            early_people,{s:a[:n] for s,a in matrices.items()},taxa,args.project)

    ref = args.prior_micro/"predictions_TRE_ONLY.parquet"
    if prior.digest(ref)!=main_effect.PRIOR_PREDICTION_SHA:
        raise ValueError("The locked meal microbiome predictions changed")
    old = pd.read_parquet(ref,columns=prior.IDENTITY+[prior.BASE,prior.MAIN])
    pd.testing.assert_frame_equal(old[prior.IDENTITY],w20[prior.IDENTITY])
    train = day.role.eq("early").to_numpy(bool)
    # Reuse the previously trained meal score in full, including early people whose daily windows were ineligible.
    inputs = microbial(meal,people,matrices,taxa,args.project,earlier[PID],old)
    predicted = estimates(day,people,inputs,train,~train,{key:s["scale"] for key,s in screen.items()})
    scores = pd.concat([a.drop(columns=CGM_VALUE).assign(model=key) for key,a in predicted.items()],ignore_index=True)
    if not np.isfinite(scores[[BASE,HOST,MICRO]]).all().all():
        raise ValueError("Some eligible daily outcomes have no finite forecast")
    p = args.work/"daily_predictions_TRE_ONLY.parquet"
    scores.to_parquet(p,index=False)
    prior.write_json(args.work/"prediction_lock.json",dict(
        code_sha256=prior.digest(Path(__file__)),prediction_sha256=prior.digest(p),
        feature_lock_sha256=prior.digest(args.day_features/"feature_lock.json"),
        w14_cgm_sha256=q["source_sha256"]["cgm"],sample_sha256=hashes,
        held_outcomes_read=False,prior_micro_predictions_sha256=main_effect.PRIOR_PREDICTION_SHA,
        selected=selected,screen=screen,windows=windows))
    print("NEXTDAY_PREDICTIONS_LOCKED",selected,len(scores),flush=True)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("project","day-features","cache","features","validated","discovery-context","prior-micro","work"):
        parser.add_argument("--"+key,type=Path,required=True)
    args = parser.parse_args()
    if args.work.resolve().is_relative_to(HERE.parents[1]):
        parser.error("Daily forecasts must remain within the private TRE work area")
    args.work.mkdir(mode=0o700,parents=True,exist_ok=False)
    source_check()
    lock(args)


if __name__=="__main__":
    run()
