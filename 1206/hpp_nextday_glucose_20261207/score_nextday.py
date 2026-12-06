"""Read held next-day outcomes only after verifying frozen forecasts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import fit_nextday as fit
from prepare_nextday import (CGM_VALUE,CHOICES,DAY,FAMILY,HELD,HERE,PID,prior,
                             read_days,signed_sources,source_check)
import score_lag as archived_metrics

DRAW = 5000
KEY = [PID,DAY,"connection_id"]


def directional(rows):
    """Family-bootstrap alignment of the frozen correction with remaining error."""
    part = rows.loc[rows.model.isin(CHOICES)]
    families = pd.Index(sorted(part[FAMILY].unique()))
    n = len(families)
    resample = np.random.default_rng(2026120704).multinomial(n,np.full(n,1/n),size=DRAW)
    rows_out,bootstrap,index = [],[],[]
    for model,g in part.groupby("model",sort=False):
        code = families.get_indexer(g[FAMILY])
        w = prior.ref.weight(g)
        delta = g[fit.MICRO].to_numpy()-g[fit.HOST].to_numpy()
        error = g[CGM_VALUE].to_numpy()-g[fit.HOST].to_numpy()
        v = np.column_stack([delta,error])
        for scope,a in (("overall",v),("within",prior.original.centered(v,g[PID]))):
            if scope=="overall":
                a = a-np.average(a,axis=0,weights=w)
            x,z = a.T
            pair = np.array([np.bincount(code,weights=w*q,minlength=n) for q in (x*z,x*x)]).T
            boot = resample@pair
            point = pair.sum(axis=0)
            if point[1]<=0 or (boot[:,1]<=0).any():
                raise ValueError("No nonzero correction in an eligible model")
            rows_out.append(point[0]/point[1])
            bootstrap.append(boot[:,0]/boot[:,1])
            index.append((model,scope))
    point = np.asarray(rows_out)
    values = np.column_stack(bootstrap)
    scale = values.std(axis=0)
    limit = np.quantile(np.max(abs(values-point)/np.maximum(scale,1e-12),axis=1),.95)
    result = {m:{} for m in CHOICES}
    for (model,scope),v,e in zip(index,point,scale):
        result[model][scope] = [float(v),float(v-limit*e),float(v+limit*e)]
    return result


def score(args):
    lock_path = args.work/"prediction_lock.json"
    lock = json.loads(lock_path.read_bytes())
    day_lock = args.day_features/"feature_lock.json"
    pred = args.work/"daily_predictions_TRE_ONLY.parquet"
    paths,expected = signed_sources(args.project)
    if (lock["w14_cgm_sha256"]!=expected["cgm"] or prior.digest(pred)!=lock["prediction_sha256"]
            or prior.digest(day_lock)!=lock["feature_lock_sha256"]
            or prior.digest(Path(fit.__file__))!=lock["code_sha256"]):
        raise ValueError("Frozen forecast, code or outcome source changed")
    a = pd.read_parquet(pred)
    if not set(a.role)==set(HELD) or a.groupby(FAMILY).role.nunique().max()!=1:
        raise ValueError("Reserved roles no longer contain the frozen disjoint families")
    r = {}
    for role,d in a.groupby("role",sort=False):
        outcomes = read_days(paths["cgm"],["connection_id",CGM_VALUE],d[PID].unique())
        joined = d.merge(outcomes,on=KEY,how="left",validate="many_to_one")
        if not np.isfinite(joined[CGM_VALUE]).all():
            raise ValueError("A frozen, quality-controlled CGM target could not be retrieved")
        met = archived_metrics.metrics(joined.rename(columns={CGM_VALUE:archived_metrics.Y}),draws=DRAW)
        for main in ("prior_static_score","additional_static_profiles"):
            a0 = met[main]["metrics"]["within"]["history_and_host_gain_pp"]
            if max(abs(x) for x in a0)>1e-8:
                raise ValueError("The static microbiome representation changed within-person forecasts")
        r[role] = dict(models=met,alignment=directional(joined))
        print("NEXTDAY_SCORED",role,joined[FAMILY].nunique(),flush=True)
    selected = lock["selected"]
    best = ("upf_lower","upf_upper") if selected in ("upf_lower","upf_upper") else (selected,)
    passed = selected is not None and all(
        table["models"][name]["families"]>=100 and all(
            table["models"][name]["metrics"][scope][reference+"_gain_pp"][1]>0
            for reference in (fit.BASE,fit.HOST) for scope in ("overall","within"))
        for name in best for table in r.values())
    static_ok = {name: all(table["models"][name]["metrics"]["overall"]["history_and_host_gain_pp"][1]>0
                           for table in r.values())
                 for name in ("prior_static_score","additional_static_profiles")}
    prior.write_json(args.output,dict(lock=lock,source=json.loads(day_lock.read_bytes()),roles=r,
                                      pass_modifier=bool(passed),replicated_static_gain=static_ok,
                                      score_sha256=prior.digest(Path(__file__)),household_draws=DRAW,
                                      point_order=["estimate","simultaneous_95_lower","simultaneous_95_upper"]))
    print("NEXTDAY_SCORE_COMPLETE",bool(passed),static_ok,flush=True)


def run():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work","day-features","project","output"):
        p.add_argument("--"+key,type=Path,required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new aggregate destination")
    source_check()
    score(args)


if __name__=="__main__":
    run()
