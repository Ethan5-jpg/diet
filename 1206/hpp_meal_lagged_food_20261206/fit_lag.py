"""Prespecify lagged food source and macronutrient modification of meal glycemia."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_sources import (DAY,FAMILY,HERE,IDS,LAG_FIELDS,PID,SOURCE,Y,
                             combined_inputs,main_effect,prior)

BASE,HOST,MICRO = "locked_main","history_and_host","microbial_modifier"
EXPOSURES = {
    "total_fiber_3":(3,("total",)),
    "wholegrain_fiber_3":(3,("wholegrain",)),
    "legume_fiber_3":(3,("legumes",)),
    "plant_sources_3":(3,SOURCE),
    "total_fiber_5":(5,("total",)),
    "carbohydrate_3":(3,("carbohydrate",)),
    "fat_3":(3,("fat",)),
}
SCALES = (.35,.7,1.)
MIN_GAIN_PP = .02
RAW = ("overall","within")
EARLY = "early"
HELD = ("w20","calendar")


def windows(d):
    spans = d.groupby(FAMILY).day.agg(["min","max"]).sort_values("min")
    edges = [spans["min"].iloc[int(len(spans)*q)] for q in (.4,.6,.8)]
    end = spans["max"].max()+pd.Timedelta(days=1)
    for start,stop in zip(edges,edges[1:]+[end]):
        a = d[FAMILY].isin(spans.index[spans["max"]<start]).to_numpy(bool)
        b = d[FAMILY].isin(spans.index[(spans["min"]>=start)&(spans["max"]<stop)]).to_numpy(bool)
        if not a.any() or not b.any() or d.loc[a,"day"].max()>=d.loc[b,"day"].min():
            raise ValueError("Early refinement windows must keep families and dates disjoint")
        yield a,b,str(start.date())


def meal_baseline(d,train,people,psc,support):
    person = pd.Index(people[PID]).get_indexer(d[PID])
    if (person<0).any():
        raise ValueError("Unmapped participant")
    designs,static,*_ = prior.context_features(d,train)
    x = designs["combined"]
    y = d[Y].to_numpy(float)
    w = prior.ref.weight(d)
    wt = np.sqrt(w[train]/w[train].sum())
    beta = np.linalg.lstsq(x[train]*wt[:,None],y[train]*wt,rcond=None)[0]
    context = x@beta
    n = len(people)
    tot = np.bincount(person[train],weights=(w*(y-context))[train],minlength=n)
    p_train = people[PID].isin(d.loc[train,PID]).to_numpy(bool)&support
    first = np.flatnonzero(~d[PID].duplicated())
    host = static[first]
    np.testing.assert_array_equal(person[first],np.arange(n))
    shift = prior.original.correction(tot,psc,host,p_train,np.ones(n)/np.sqrt(p_train.sum()))
    shift[~support] = 0.
    return context+shift[person],x,host,person


def prepare_days(d,train,people,matrices,taxa,project,lagged):
    p_train = people[PID].isin(d.loc[train,PID]).to_numpy(bool)
    _,_,pcs,supported,_ = main_effect.substrate(project,people,p_train,matrices,taxa)
    base,x,host,index = meal_baseline(d,train,people,pcs,supported)
    uid_cols = [PID,FAMILY,DAY,"role"]
    chosen = d[uid_cols].assign(target=d[Y].to_numpy(float),base=base,train_flag=train.astype(int))
    design_labels = [f"context_{i}" for i in range(x.shape[1])]
    combined = pd.concat([chosen,pd.DataFrame(x,columns=design_labels,index=d.index)],axis=1)
    daily = combined.groupby(uid_cols,as_index=False,sort=False).mean(numeric_only=True)
    daily = daily.merge(lagged,on=uid_cols,how="left",validate="one_to_one")
    if daily[["complete_3","complete_5"]].isna().any().any() or not daily.train_flag.isin([0,1]).all():
        raise ValueError("The diary history cannot be aligned to the correct outcome day")
    selected = pd.Index(people[PID]).get_indexer(daily[PID])
    return daily,base,daily[design_labels].to_numpy(float),host[selected],pcs[selected],supported[selected]


def person_center(x,d):
    return prior.original.centered(x,d[PID])


def norm(values,train):
    p = np.quantile(values[train],[.01,.99],axis=0)
    x = np.clip(values,p[0],p[1])
    mu,sigma = x[train].mean(axis=0),x[train].std(axis=0)
    return (x-mu)/np.maximum(sigma,1e-8)


def partial_fit(d, y, x, protect, train, within_fraction, alpha):
    w = prior.ref.weight(d.loc[train])
    w = np.sqrt(w/w.sum())
    weights = w[:,None]
    # Stabilize baseline directions that have weak or nearly collinear support in shorter diary cohorts.
    ref_scale = np.maximum(np.sqrt(np.sum((protect[train]*weights)**2,axis=0)),.1)
    ref = protect/ref_scale
    ref_fit = ref[train]*weights
    beta = np.linalg.solve(ref_fit.T@ref_fit+.03*np.eye(ref_fit.shape[1]),
                           ref_fit.T@(x[train]*weights))
    z = x-ref@beta
    train_z,target = z[train],y[train]
    if within_fraction:
        fit_days = d.loc[train]
        a = np.sqrt(1-within_fraction)
        b = np.sqrt(within_fraction)
        fit = np.vstack([a*train_z*weights,b*person_center(train_z,fit_days)*weights])
        target = np.r_[a*target*w,b*person_center(target[:,None],fit_days)[:,0]*w]
    else:
        fit,target = train_z*weights,target*w
    norm2 = np.sum(fit**2,axis=0)
    scale = np.maximum(np.sqrt(norm2),.1)
    fit /= scale
    coef = np.linalg.solve(fit.T@fit+alpha*np.eye(fit.shape[1]),fit.T@target)
    correction = (z/scale)@coef
    limit = 3*np.linalg.norm(w*y[train])
    return np.clip(correction,-limit,limit)


def filter_days(d,mask,n):
    subset = d.loc[mask & d[f"complete_{n}"]]
    enough = subset.groupby(PID)[PID].transform("size").ge(2)
    return d.index.isin(subset.index[enough])


def compare(d,ctx,host,micro,supported,train,test,name):
    days,columns = EXPOSURES[name]
    needed = np.array([filter_days(d,use,days) for use in (train,test)])
    use = needed.any(axis=0)
    x = d.loc[use].reset_index(drop=True)
    fit,predict = needed[:,use]
    if min(x.loc[fit,FAMILY].nunique(),x.loc[predict,FAMILY].nunique())<50:
        return None
    hist = norm(x[[f"{key}_{days}" for key in LAG_FIELDS]].to_numpy(float),fit)
    position = [LAG_FIELDS.index(key) for key in columns]
    dose = hist[:,position]
    raw_y,base = x.target.to_numpy(float),x.base.to_numpy(float)
    static = host[use]
    a,_,b,c = static[:,1:5].T
    clinical = np.column_stack([static[:,1:],a*a,b*b,c*c,a*b,a*c,b*c])
    control = np.column_stack([hist,dose**2,(clinical[:,:,None]*dose[:,None,:]).reshape(len(x),-1)])
    main = np.column_stack([ctx[use],micro[use]])
    common = base+partial_fit(x,raw_y-base,control,main,fit,.3,.12)
    products = (micro[use,:,None]*dose[:,None,:]).reshape(len(x),-1)
    joint_fit = fit & supported[use]
    adjustment = partial_fit(x,raw_y-common,products,np.column_stack([main,control]),joint_fit,.75,.45)
    adjustment[~supported[use]] = 0.
    columns = [PID,FAMILY,DAY,"role"]
    return x.loc[predict,columns+["target"]].assign(**{
        BASE:base[predict],HOST:common[predict],MICRO:adjustment[predict],
    })


def dev_scores(d,scales=SCALES):
    y,p,q,z = (d[col].to_numpy(float) for col in ("target",BASE,HOST,MICRO))
    matrix = np.column_stack([y,p,q,q[:,None]+z[:,None]*np.asarray(scales)[None,:]])
    w = prior.ref.weight(d)
    stats = []
    for data in (matrix,person_center(matrix,d)):
        yy = data[:,0]
        denom = w@(yy-np.average(yy,weights=w))**2
        if denom <= 0:
            raise ValueError("Outcome variation is absent in a forward window")
        sse = w@((yy[:,None]-data[:,1:])**2)
        stats.append(100*(sse[:2,None]-sse[2:])/denom)
    return np.asarray(stats)


def discover(d,lagged,matrices,taxa,project):
    records = []
    people = main_effect.get_people(d)
    for tr,va,date in windows(d):
        daily,_,protect,host,micro,support = prepare_days(d,tr,people,matrices,taxa,project,lagged)
        validation = daily[FAMILY].isin(d.loc[va,FAMILY]).to_numpy(bool)
        trained = daily.train_flag.to_numpy(bool)
        result = {}
        for name in EXPOSURES:
            pred = compare(daily,protect,host,micro,support,trained,validation,name)
            if pred is not None:
                gains = dev_scores(pred)
                result[name] = dict(families=int(pred[FAMILY].nunique()),days=len(pred),gains_pp=gains.tolist())
        records.append(dict(first_day=date,models=result))
        print("LAG_FORWARD_WINDOW",date,len(result),flush=True)
    screen = {}
    for name in EXPOSURES:
        complete = all(name in record["models"] for record in records)
        if not complete:
            screen[name] = dict(scale=.35,passes=False,insufficient_families=True)
            continue
        history = np.array([record["models"][name]["gains_pp"] for record in records])
        min_avg = history.mean(axis=0).min(axis=(0,1))
        wins = (history.min(axis=(1,2))>0).sum(axis=0)
        accept = (min_avg>=MIN_GAIN_PP)&(wins>=2)
        k = int(np.argmax(np.where(accept,min_avg,-np.inf) if accept.any() else min_avg))
        screen[name] = dict(scale=SCALES[k],passes=bool(accept[k]),minimum_mean_pp=float(min_avg[k]),
                            positive_windows=int(wins[k]),mean_gains_pp=history.mean(axis=0)[:,:,k].tolist())
    passers = [key for key,v in screen.items() if v["passes"]]
    picked = max(passers,key=lambda key:screen[key]["minimum_mean_pp"]) if passers else None
    return picked,screen,records


def freeze(args):
    d,w20,_,receipt = combined_inputs(args)
    signed = json.loads((args.lagged/"lag_receipt.json").read_bytes())
    feature = args.lagged/"lagged_features_TRE_ONLY.parquet"
    checks = dict(feature_sha256=feature,code_sha256=HERE/"prepare_sources.py",meal_cache_sha256=args.cache,
                  context_sha256=args.discovery_context/"context_TRE_ONLY.parquet")
    if signed["w20_features_sha256"]!=receipt["feature_sha256"] or any(
            prior.digest(path)!=signed[key] for key,path in checks.items()):
        raise ValueError("The food-source preparation changed before freezing")
    lagged = pd.read_parquet(feature)
    people = main_effect.get_people(d)
    matrices,taxa,_,shas = prior.verify_and_load(args.project,people,prior.digest)
    train = d.role.eq(EARLY).to_numpy(bool)
    early_people = int(d.loc[train,PID].nunique())
    earlier = {key:x[:early_people] for key,x in matrices.items()}
    private_dev = d.loc[train].copy()
    selected,screen,dev = discover(private_dev,lagged.loc[lagged.role.eq(EARLY)],earlier,taxa,args.project)
    day_d,base,ctx,host,pc,support = prepare_days(d,train,people,matrices,taxa,args.project,lagged)
    old_path = args.prior_micro/"predictions_TRE_ONLY.parquet"
    if prior.digest(old_path)!=main_effect.PRIOR_PREDICTION_SHA:
        raise ValueError("The retained two-site microbiome main effect prediction changed")
    old = pd.read_parquet(old_path,columns=prior.IDENTITY+[prior.MAIN])
    pd.testing.assert_frame_equal(w20[prior.IDENTITY],old[prior.IDENTITY])
    np.testing.assert_allclose(base[d.role.eq("w20")],old[prior.MAIN],atol=1e-8,rtol=0)
    t = day_d.train_flag.to_numpy(bool)
    held = {}
    for role in HELD:
        val = day_d.role.eq(role).to_numpy(bool)
        output = []
        for method in EXPOSURES:
            rows = compare(day_d,ctx,host,pc,support,t,val,method)
            if rows is None:
                continue
            if rows.target.notna().any():
                raise ValueError("The frozen cohort's outcome is visible")
            rows[MICRO] = rows[HOST]+screen[method]["scale"]*rows[MICRO]
            output.append(rows.drop(columns="target").assign(model=method))
        if not output:
            raise ValueError("No supported analysis in held family role")
        table = args.work/f"{role}_forecasts_TRE_ONLY.parquet"
        pd.concat(output,ignore_index=True).to_parquet(table,index=False)
        held[role] = prior.digest(table)
    key = d.loc[d.role.eq("calendar"),[PID,DAY,FAMILY,"meal_row"]].copy()
    key.meal_row = key.meal_row.astype(int)
    key_path = args.work/"calendar_index_TRE_ONLY.parquet"
    key.to_parquet(key_path,index=False)
    prior.write_json(args.work/"prediction_lock.json",dict(
        prediction_sha256=held,calendar_index_sha256=prior.digest(key_path),screen=screen,
        code_sha256=prior.digest(Path(__file__)),feature_code_sha256=signed["code_sha256"],
        features_sha256=signed["w20_features_sha256"],features_receipt_sha256=prior.digest(args.features/"features_receipt.json"),
        cache_sha256=signed["meal_cache_sha256"],lagged_sha256=signed["feature_sha256"],
        prior_micro_sha256=main_effect.PRIOR_PREDICTION_SHA,source_sha256=shas,
        selection=selected,windows=dev,development_people=early_people,
        validation_outcomes_read=False,criteria="Both scopes and both references must have positive simultaneous lower bounds in both held family roles",
    ))
    print("LAG_MODEL_PREDICTIONS_FROZEN",selected,flush=True)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache","features","validated","discovery-context","lagged","project","prior-micro","work"):
        parser.add_argument("--"+key,type=Path,required=True)
    args = parser.parse_args()
    if args.work.resolve().is_relative_to(HERE.parents[1]):
        parser.error("Private forecasts must remain in the TRE work area")
    args.work.mkdir(mode=0o700,parents=True,exist_ok=False)
    main_effect.assert_sources()
    freeze(args)


if __name__=="__main__":
    run()
