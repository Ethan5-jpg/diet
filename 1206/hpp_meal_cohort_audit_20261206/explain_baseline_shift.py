"""Explain the frozen early clinical/diet baseline's mean prediction shift."""
import argparse
import json
from pathlib import Path

import audit_cohorts as audit
from audit_cohorts import replay
import numpy as np
import pandas as pd

OUTCOME = replay.Y
MODEL_FIELDS = replay.INPUTS
FEATURES = replay.original.HOST+replay.original.MEAL+["baseline_glucose","pre_slope_per_min"]


def design(d, train):
    values,missing = replay.original.design(d,FEATURES,train)
    missing_names = [name+"_missing" for name,present in zip(
        FEATURES,(~np.isfinite(d[FEATURES].to_numpy(float)[train])).any(axis=0),strict=True) if present]
    curves = values[:,[FEATURES.index(k) for k in ("carb","fiber_density")]]**2
    names = ["intercept"]+FEATURES+["carb_squared","fiber_density_squared"]+missing_names
    return np.column_stack([np.ones(len(d)),values,curves,missing]),names


def mean_row(d, matrix):
    w = 1/d.groupby("participant_id").participant_id.transform("size").to_numpy(float)
    return np.average(matrix,axis=0,weights=w)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("discovery","outside-scratch","project","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    lock=json.loads((replay.OUTSIDE/"frozen_prediction_receipt.json").read_text())
    files=[(args.discovery,lock["discovery_sha256"]),
           (args.outside_scratch/"features.parquet",lock["features_sha256"]),
           (args.outside_scratch/"labels.parquet",lock["labels_sha256"]),
           (replay.PREVIOUS/"compare_meals.py",replay.CODE_SHA)]
    for path,want in files:
        if replay.digest(path)!=want:
            raise ValueError("Frozen baseline input changed")
    discovery=pd.read_parquet(args.discovery,columns=MODEL_FIELDS+[OUTCOME,"day","cv_fold"])
    ext=pd.read_parquet(args.outside_scratch/"features.parquet",columns=["meal_row"]+MODEL_FIELDS)
    y=pd.read_parquet(args.outside_scratch/"labels.parquet",columns=replay.ID+[OUTCOME])
    pd.testing.assert_frame_equal(ext[replay.ID],y[replay.ID])
    ext[OUTCOME]=y[OUTCOME]
    (training,testing),=replay.original.partitions(discovery,"later_calendar")
    early=discovery.loc[training].reset_index(drop=True)
    late=discovery.loc[testing].reset_index(drop=True)
    combined=pd.concat([early[MODEL_FIELDS+[OUTCOME]],late[MODEL_FIELDS],ext[MODEL_FIELDS]],ignore_index=True)
    train=np.arange(len(combined))<len(early)
    x,names=design(combined,train)
    w=1/combined.groupby("participant_id").participant_id.transform("size").to_numpy(float)
    w=np.sqrt(w/w[train].sum())
    coefficients=np.linalg.lstsq(x[train]*w[train,None],combined.loc[train,OUTCOME].to_numpy(float)*w[train],rcond=None)[0]
    prediction=x@coefficients
    old_and_new=replay.earlier_predictions(early,pd.concat([late[MODEL_FIELDS],ext[MODEL_FIELDS]],ignore_index=True))
    np.testing.assert_allclose(prediction[~train],old_and_new[:,0],rtol=0,atol=1e-9)
    early_features=mean_row(early,x[train])
    early_y=float(mean_row(early,early[OUTCOME]))
    early_hat=float(early_features@coefficients)
    outside_x=x[len(early)+len(late):]
    recent=replay.matched_later_mask(ext,args.project,late.day.min())
    cohorts=[("original_late",late,x[len(early):len(early)+len(late)]),("outside_all",ext,outside_x),
             ("outside_same_period",ext.loc[recent],outside_x[recent])]
    results={}
    for name,frame,rows in cohorts:
        xbar=mean_row(frame,rows)
        observed=float(mean_row(frame,frame[OUTCOME]))
        predicted=float(xbar@coefficients)
        contributions=dict(zip(names,((xbar-early_features)*coefficients).tolist(),strict=True))
        np.testing.assert_allclose(sum(contributions.values()),predicted-early_hat,rtol=0,atol=1e-10)
        results[name]=dict(people=int(frame.participant_id.nunique()),observed=observed,predicted=predicted,
                           mean_underprediction=observed-predicted,
                           change_in_observed_from_early=observed-early_y,
                           change_in_predicted_from_early=predicted-early_hat,
                           mean_prediction_shift_by_term=contributions)
        top=sorted(contributions.items(),key=lambda q:abs(q[1]),reverse=True)[:5]
        print("BASELINE_SHIFT",name,results[name]["people"],round(observed,4),round(predicted,4),
              round(observed-early_y,4),round(predicted-early_hat,4),
              [(n,round(effect,4)) for n,effect in top],flush=True)
    result=dict(early_observed_mean=early_y,early_predicted_mean=early_hat,groups=results,
                diagnostic="Additive accounting for the fixed model, not a causal comparison of features")
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print("HPP_BASELINE_SHIFT_COMPLETE",round(early_y,4),round(early_hat,4),flush=True)


if __name__=="__main__":
    main()
