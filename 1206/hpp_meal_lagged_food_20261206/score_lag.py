"""Score frozen HPP lagged-diet predictors on two non-development household cohorts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
import pandas as pd

import fit_lag
from fit_lag import BASE,DAY,FAMILY,HELD,HOST,MICRO,PID,RAW,Y,person_center,prior

DRAWS = 5000
MIN_CONFIRM_FAMILIES = 100
KEYS = [PID,FAMILY,DAY]
NAMES = (BASE,HOST,MICRO)


def w20_outcomes(dataset, features, forecast, workers):
    joined = pd.read_parquet(features/"reserved_features_TRE_ONLY.parquet")
    wanted = pd.MultiIndex.from_frame(forecast[KEYS].drop_duplicates())
    used = joined.loc[pd.MultiIndex.from_frame(joined[KEYS]).isin(wanted)].copy()
    cfg,cgm = prior.read_config()
    index = dict(tuple(prior.index_for(dataset,used[PID].unique()).groupby(PID)))
    jobs = ((pid,index[pid],group) for pid,group in used.groupby(PID))
    labels = pd.Series(np.nan,index=used.index)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        reader = partial(prior.labels,dataset=dataset,config=cfg,cgm=cgm)
        for j, result in enumerate(pool.map(reader,jobs),1):
            labels.loc[result.index] = result.to_numpy(float)
            if j%200==0:
                print("LAG_W20_OUTCOMES",j,flush=True)
    if not np.isfinite(labels).all():
        raise ValueError("The original W20 meal outcome could not be reproduced")
    return used.assign(**{Y:labels}).groupby(KEYS,as_index=False)[Y].mean()


def calendar_outcomes(cache, index):
    keys = pd.read_parquet(index).drop(columns="meal_row").reset_index(drop=True)
    ids = keys[PID].unique().tolist()
    raw = pd.read_parquet(cache,columns=KEYS+[Y],filters=[(PID,"in",ids)])
    pd.testing.assert_frame_equal(raw[KEYS].reset_index(drop=True),keys)
    if not np.isfinite(raw[Y].to_numpy(float)).all():
        raise ValueError("Calendar holdout has missing archived meal outcomes")
    return raw.groupby(KEYS,as_index=False)[Y].mean()


def metrics(rows,draws=DRAWS):
    by_model = {}
    expected = pd.Index(sorted(rows[FAMILY].unique()))
    n = len(expected)
    samples = np.random.default_rng(2641206).multinomial(n,np.full(n,1/n),size=draws)
    points,replicates,locations = [],[],[]
    for model,d in rows.groupby("model",sort=False):
        d = d.reset_index(drop=True)
        if d.duplicated(KEYS).any():
            raise ValueError("A prediction was duplicated within a candidate")
        code = expected.get_indexer(d[FAMILY])
        w = prior.ref.weight(d)
        p = d[[Y]+list(NAMES)].to_numpy(float)
        target = dict(people=int(d[PID].nunique()),families=int(d[FAMILY].nunique()),days=len(d),metrics={})
        by_model[model] = target
        for scope,a in zip(RAW,(p,person_center(p,d))):
            y,pred = a[:,0],a[:,1:]
            err = (y[:,None]-pred)**2
            comparisons = np.column_stack([err[:,0]-err[:,2],err[:,1]-err[:,2]])
            centered = y-np.average(y,weights=w)
            moments = np.column_stack([np.ones(len(w)),centered,centered**2,comparisons])
            blocks = np.column_stack([np.bincount(code,weights=w*v,minlength=n) for v in moments.T])
            resample = samples@blocks
            boot_denom = resample[:,[2]]-resample[:,[1]]**2/resample[:,[0]]
            denom = w@centered**2
            if denom<=0 or (boot_denom<=0).any() or not np.isfinite(boot_denom).all():
                raise ValueError("The eligible households do not support a score interval")
            target["metrics"][scope] = dict(r2=dict(zip(NAMES,(1-(w@err)/denom).tolist())))
            points.extend(100*(w@comparisons)/denom)
            replicates.append(100*resample[:,3:]/boot_denom)
            locations.extend((model,scope,k) for k in (BASE,HOST))
    observed = np.array(points)
    boot = np.column_stack(replicates)
    scale = boot.std(axis=0)
    critical = np.quantile(np.max(abs(boot-observed)/np.maximum(scale,1e-12),axis=1),.95)
    for (model,scope,reference),point,err in zip(locations,observed,scale):
        by_model[model]["metrics"][scope][reference+"_gain_pp"] = [
            float(point),float(point-critical*err),float(point+critical*err)]
    return by_model


def score(args):
    lock = json.loads((args.work/"prediction_lock.json").read_bytes())
    source = args.features/"features_receipt.json"
    forecast_paths = {role:args.work/f"{role}_forecasts_TRE_ONLY.parquet" for role in HELD}
    calendar_index = args.work/"calendar_index_TRE_ONLY.parquet"
    checks = dict(code_sha256=Path(fit_lag.__file__),feature_code_sha256=fit_lag.HERE/"prepare_sources.py",
                  features_sha256=args.features/"reserved_features_TRE_ONLY.parquet",
                  features_receipt_sha256=source,calendar_index_sha256=calendar_index,cache_sha256=args.cache)
    if any(prior.digest(path)!=lock[key] for key,path in checks.items()) or any(
            prior.digest(path)!=lock["prediction_sha256"][key] for key,path in forecast_paths.items()):
        raise ValueError("A frozen feature, forecast or calendar identity changed")
    cgm_signature = json.loads(source.read_bytes())
    if (cgm_signature["meal_code_sha256"] != prior.digest(prior.REFERENCE/"hppmeal/cgm.py")
            or cgm_signature["meal_config_sha256"] != prior.digest(prior.REFERENCE/"config/default.json")):
        raise ValueError("The original CGM outcome implementation changed")
    result = {}
    for role,path in forecast_paths.items():
        a = pd.read_parquet(path)
        y = (w20_outcomes(args.dataset,args.features,a,args.workers) if role=="w20"
             else calendar_outcomes(args.cache,calendar_index))
        a = a.merge(y,on=KEYS,how="left",validate="many_to_one")
        if a[Y].isna().any():
            raise ValueError("One masked outcome could not be aligned")
        result[role] = metrics(a)
        print("LAG_SCORED",role,len(result[role]),flush=True)
    choice = lock["selection"]
    passed = choice is not None and all(
        choice in models and models[choice]["families"]>=MIN_CONFIRM_FAMILIES and all(
            models[choice]["metrics"][scope][ref+"_gain_pp"][1]>0
            for scope in RAW for ref in (BASE,HOST))
        for models in result.values())
    prior.write_json(args.output,dict(lock=lock,results=result,minimum_confirm_families=MIN_CONFIRM_FAMILIES,
        passed=bool(passed),retained=choice if passed else BASE,score_code_sha256=prior.digest(Path(__file__)),
        family_draws=DRAWS,interval_order=["point","simultaneous_95_lower","simultaneous_95_upper"]))
    print("LAG_VALIDATION_COMPLETE",bool(passed),flush=True)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset","features","cache","work","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--workers",type=int,default=16)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new aggregation path")
    fit_lag.main_effect.assert_sources()
    score(args)


if __name__=="__main__":
    run()
