"""Evaluate frozen oral functional modification models on reserved HPP meal households."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
import pandas as pd

import fit_function as fit
from function_sources import FAMILY,HERE,PID,Y,prior,source_check
from score_lag import metrics
import prepare_reserved as reserve

DRAWS = 5000
N_MIN = 100


def outcomes(args,design):
    path = args.features/"reserved_features_TRE_ONLY.parquet"
    old = pd.read_parquet(path)
    keys = pd.MultiIndex.from_frame(design[prior.IDENTITY].drop_duplicates())
    held = old.loc[pd.MultiIndex.from_frame(old[prior.IDENTITY]).isin(keys)].copy()
    if len(held)!=len(keys):
        raise ValueError("The frozen meal windows cannot be located")
    cfg,cgm = reserve.read_config()
    index = dict(tuple(reserve.index_for(args.dataset,held[PID].unique()).groupby(PID)))
    jobs = ((pid,index[pid],group) for pid,group in held.groupby(PID))
    y = pd.Series(np.nan,index=held.index)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        reader = partial(reserve.labels,dataset=args.dataset,config=cfg,cgm=cgm)
        for j,result in enumerate(pool.map(reader,jobs),1):
            y.loc[result.index] = result.to_numpy(float)
            if j%400==0:
                print("FUNCTION_MEAL_REPLAY",j,flush=True)
    if not np.isfinite(y).all():
        raise ValueError("Some frozen meals have no comparable outcome")
    return held[prior.IDENTITY].assign(**{Y:y})


def assess(args):
    lock_path = args.work/"prediction_lock.json"
    lock = json.loads(lock_path.read_bytes())
    pred_path = args.work/"function_predictions_TRE_ONLY.parquet"
    if (prior.digest(pred_path)!=lock["prediction_sha256"] or prior.digest(Path(fit.__file__))!=lock["code_sha256"]
            or prior.digest(args.source_data/"function_lock.json")!=lock["source_lock_sha256"]
            or prior.digest(args.features/"reserved_features_TRE_ONLY.parquet")!=lock["w20_features_sha256"]):
        raise ValueError("Reserved meal forecasts or feature inputs changed")
    receipt = json.loads((args.features/"features_receipt.json").read_bytes())
    if (receipt["meal_code_sha256"]!=prior.digest(prior.REFERENCE/"hppmeal/cgm.py")
            or receipt["meal_config_sha256"]!=prior.digest(prior.REFERENCE/"config/default.json")):
        raise ValueError("The archived meal response definition changed")
    d = pd.read_parquet(pred_path)
    if d.duplicated(prior.IDENTITY+["model"]).any():
        raise ValueError("Duplicate meal forecasts")
    t = outcomes(args,d)
    z = d.merge(t,on=prior.IDENTITY,how="left",validate="many_to_one")
    if not np.isfinite(z[Y]).all():
        raise ValueError("Some frozen predictions lack valid evaluations")
    # The previous scoring helper uses a per-person key called day. Use the exact meal timestamp as that key here.
    z["day"] = z.start_utc
    branches = dict(all_meals=np.ones(len(z),dtype=bool),libre_pro=z.device.eq(fit.DEVICE_PRO),
                    libre_pro_iq=z.device.eq(fit.DEVICE_IQ),same_device_quarter=z.common_support)
    result,coverage = {},{}
    for role,mask in branches.items():
        data = z.loc[mask].copy()
        meals = data.loc[data.model.eq(fit.PRIMARY)]
        nf = int(meals[FAMILY].nunique())
        coverage[role] = dict(people=int(meals[PID].nunique()),families=nf,meals=len(meals),eligible=nf>=N_MIN)
        if nf>=N_MIN:
            result[role] = metrics(data,draws=DRAWS)
        print("FUNCTION_SCORED",role,nf,len(meals),flush=True)
    passes = all(role in result and all(
        result[role][fit.PRIMARY]["metrics"][scope][anchor+"_gain_pp"][1]>0
        for anchor in (fit.BASE,fit.HOST) for scope in ("overall","within"))
        for role in branches)
    main = all(role in result and result[role]["functional_main"]["metrics"]["overall"][fit.HOST+"_gain_pp"][1]>0
               for role in ("all_meals","libre_pro","libre_pro_iq"))
    prior.write_json(args.output,dict(lock=lock,coverage=coverage,reserved_results=result,
        primary_passes_devices_and_common_support=bool(passes),replicated_function_main=bool(main),
        score_code_sha256=prior.digest(Path(__file__)),household_resamples=DRAWS,
        interval_order=["estimate","simultaneous_95_lower","simultaneous_95_upper"]))
    print("FUNCTION_VALIDATION_COMPLETE",bool(passes),bool(main),flush=True)


def run():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset","features","source-data","work","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--workers",type=int,default=16)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new aggregate path")
    source_check()
    assess(args)


if __name__=="__main__":
    run()
