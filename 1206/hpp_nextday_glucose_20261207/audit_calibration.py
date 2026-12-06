"""Audit mean calibration of the locked next-day forecasts without fitting new models."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import fit_nextday as fit
from prepare_nextday import CGM_VALUE,DAY,FAMILY,PID,prior,read_days,signed_sources,source,source_check


def metrics(d,scope):
    w = prior.ref.weight(d)
    w /= w.sum()
    y = d[CGM_VALUE].to_numpy(float)
    p = d[fit.MICRO].to_numpy(float)
    err = y-p
    mean = float(w@err)
    var = w@(y-w@y)**2
    centered = prior.original.centered(np.column_stack([y,p]),d[PID])
    return dict(scope=scope,people=int(d[PID].nunique()),families=int(d[FAMILY].nunique()),days=len(d),
                observed_mean=float(w@y),predicted_mean=float(w@p),mean_residual=mean,
                r2=float(1-(w@err**2)/var),mean_centered_r2=float(1-(w@(err-mean)**2)/var),
                within_r2=float(1-(w@((centered[:,0]-centered[:,1])**2))/(w@(centered[:,0]**2))))


def audit(args):
    lock = json.loads((args.work/"prediction_lock.json").read_bytes())
    p = args.work/"daily_predictions_TRE_ONLY.parquet"
    paths,h = signed_sources(args.project)
    if prior.digest(p)!=lock["prediction_sha256"] or h["cgm"]!=lock["w14_cgm_sha256"]:
        raise ValueError("A calibration input changed")
    f = pd.read_parquet(p)
    f = f.loc[f.model.eq("prior_static_score")].copy()
    expected = [PID,DAY,"connection_id"]
    y = read_days(paths["cgm"],["connection_id",CGM_VALUE],f[PID].unique())
    d = f.merge(y,on=expected,how="left",validate="one_to_one")
    if not np.isfinite(d[CGM_VALUE]).all():
        raise ValueError("A frozen daily outcome cannot be matched for calibration")
    metadata = args.project/"analysis/shared/cgm_person_connection_selection_TRE_ONLY.parquet"
    fields = [PID,"connection_id","device","person_phenotype_selected_connection"]
    cgm = pq.read_table(metadata,columns=fields,filters=source.FLAGS).to_pandas(ignore_metadata=True)
    chosen = cgm.loc[cgm.person_phenotype_selected_connection.eq(True)].drop(columns=fields[-1])
    d = d.merge(chosen,on=[PID,"connection_id"],how="left",validate="many_to_one")
    if d.device.isna().any():
        raise ValueError("The locked CGM connections do not match device metadata")
    out = {}
    for role,g in d.groupby("role",sort=False):
        out[role] = dict(all=metrics(g,"all"),
             by_device=[metrics(s,name) for name,s in g.groupby("device") if s[FAMILY].nunique()>=100])
        print(role,[(r["scope"],r["families"],round(r["mean_residual"],5),round(r["r2"],5),
                     round(r["mean_centered_r2"],5),round(r["within_r2"],5))
                     for r in [out[role]["all"],*out[role]["by_device"]]],flush=True)
    prior.write_json(args.output,dict(prediction_sha256=lock["prediction_sha256"],roles=out))


def run():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("project","work","output"):
        p.add_argument("--"+key,type=Path,required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new aggregate output path")
    source_check()
    audit(args)


if __name__=="__main__":
    run()
