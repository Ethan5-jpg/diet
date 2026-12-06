"""Freeze oral pathway and dual-site microbial modification forecasts by CGM device."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from function_sources import (DAY,FAMILY,HERE,PID,Y,history,main_effect,prior,source_check)
import fit_lag as lag

BASE,HOST,MICRO = lag.BASE,lag.HOST,lag.MICRO
PRIMARY = "abundance_carb"
DEVICE_PRO = "abbott_freestyle_libre_pro"
DEVICE_IQ = "abbott_freestyle_libre_pro_iq"
EFFECTS = (PRIMARY,"reporting_carb","coverage_carb","abundance_fiber","abundance_carb_state","device_partial_pooling")


def read_development_outcomes(args,d):
    roles = d.role.to_numpy()
    used = roles=="calendar"
    ids = d.loc[used,PID].unique().tolist()
    key = [PID,FAMILY,DAY,"hour_sin","hour_cos"]
    y = pd.read_parquet(args.cache,columns=key+[Y],filters=[(PID,"in",ids)])
    pd.testing.assert_frame_equal(y[key].reset_index(drop=True),d.loc[used,key].reset_index(drop=True))
    d = d.copy()
    d.loc[used,Y] = y[Y].to_numpy(float)
    if not d.loc[roles=="w20",Y].isna().all() or not np.isfinite(d.loc[roles!="w20",Y]).all():
        raise ValueError("Original development and reserved outcomes are not disjoint")
    return d


def standardize(x,train):
    return lag.norm(np.asarray(x,float),train)


def center_finite(x,train):
    good = np.isfinite(x[train]).mean(axis=0)>=.05
    a = x[:,good].copy()
    median = np.nanmedian(a[train],axis=0)
    a = np.where(np.isfinite(a),a,median)
    return standardize(a,train)


def axes(z,train,count=6):
    a = z[train]-z[train].mean(axis=0)
    val,axis = np.linalg.eigh(a.T@a)
    if len(val)<count or (val[-count:]<=1e-8).any():
        raise ValueError("Insufficient supported functional dimensions")
    chosen = (z-z[train].mean(axis=0))@axis[:,-count:]
    return chosen/chosen[train].std(axis=0)


def encode(raw,train):
    a,h = raw["abundance"],raw["coverage"]
    totals = np.nansum(a,axis=1)
    frac = a/np.where(totals>0,totals,1)[:,None]
    x = center_finite(np.log1p(1e4*frac),train)
    c = center_finite(np.arcsin(np.sqrt(np.clip(h,0,1))),train)
    reported = np.isfinite(a)
    varying = (reported[train].mean(axis=0)>.05)&(reported[train].mean(axis=0)<.95)
    s = standardize(reported[:,varying],train)
    return dict(abundance=axes(x,train),coverage=axes(c,train),reporting=axes(s,train))


def tech_depth(technical,train):
    tech = np.log1p(technical)
    if not np.isfinite(tech[train]).any(axis=0).all():
        raise ValueError("Historical oral sequencing depth is missing")
    med = np.nanmedian(tech[train],axis=0)
    vec = np.where(np.isfinite(tech),tech,med)
    return np.column_stack([standardize(vec,train),~np.isfinite(tech)])


def innovations(d,train,static,state,diet):
    x = d[["log_energy","protein","hour_sin","hour_cos","log_gap","baseline_glucose"]].to_numpy(float)
    med = np.nanmedian(x[train],axis=0)
    z = standardize(np.where(np.isfinite(x),x,med),train)
    design = np.column_stack([static,z, z[:,[0,1,5]]**2,state,diet])
    y = standardize(d[["carb","fiber_density"]],train)
    w = np.sqrt(prior.ref.weight(d.loc[train])/d.loc[train,PID].nunique())
    a = design[train]*w[:,None]
    beta = np.linalg.solve(a.T@a+.03*np.eye(a.shape[1]),a.T@(y[train]*w[:,None]))
    delta = y-design@beta
    bounds = np.quantile(delta[train],[.01,.99],axis=0)
    return np.clip(delta,bounds[0],bounds[1])


def calibration(d,y,base,train):
    weights = prior.ref.weight(d.loc[train])
    r = d.loc[train,["device"]].assign(weighted=(y-base)[train]*weights,w=weights)
    t = r.groupby("device",observed=True)[["weighted","w"]].sum()
    offset = t.weighted/(t.w+25.)
    return base+d.device.map(offset).fillna(0).to_numpy(float),offset.to_dict()


def model_suite(d,train,static,pc,path,technical,design,state,diet,base):
    y = d[Y].to_numpy(float)
    devices = pd.get_dummies(d.device,drop_first=True,dtype=float).to_numpy()
    calibrated,offset = calibration(d,y,base,train)
    protect = np.column_stack([static,pc,devices])
    technical_main = calibrated+lag.partial_fit(d,y-calibrated,technical,protect,train,0.,.20)
    func = np.column_stack(list(path.values()))
    func_main = technical_main+lag.partial_fit(d,y-technical_main,func,
                      np.column_stack([protect,technical]),train,0.,.35)
    dose = innovations(d,train,static,state,diet)
    carb,fiber = dose.T
    cov = np.column_stack([static[:,1:],technical,devices,state,dose])
    clin_products = (dose[:,:,None]*cov[:,None,:]).reshape(len(d),-1)
    joint_protect = np.column_stack([design,func,pc,devices,technical])
    host = func_main+.5*lag.partial_fit(d,y-func_main,clin_products,joint_protect,train,.75,.45)
    a = (dose[:,:,None]*pc[:,None,:]).reshape(len(d),-1)
    h = np.column_stack([joint_protect,clin_products])
    taxonomy = host+.5*lag.partial_fit(d,y-host,a,h,train,.85,.40)
    controlled = np.column_stack([h,a])
    features = {
        PRIMARY:path["abundance"]*carb[:,None],
        "reporting_carb":path["reporting"]*carb[:,None],
        "coverage_carb":path["coverage"]*carb[:,None],
        "abundance_fiber":path["abundance"]*fiber[:,None],
        "abundance_carb_state":path["abundance"]*(carb*state)[:,None],
    }
    residual = y-taxonomy
    fix = {key:lag.partial_fit(d,residual,v,controlled,train,.85,.50) for key,v in features.items()}
    mixed = fix[PRIMARY].copy()
    for name in (DEVICE_PRO,DEVICE_IQ):
        matches = d.device.eq(name).to_numpy(bool)
        local = train & matches
        if d.loc[local,FAMILY].nunique()>=100:
            local_fit = lag.partial_fit(d,residual,features[PRIMARY],controlled,local,.85,.65)
            mixed[matches] = .5*(mixed[matches]+local_fit[matches])
    fix["device_partial_pooling"] = mixed
    out = dict(sensor_calibration=(base,calibrated),
               functional_main=(technical_main,func_main),taxonomic_interactions=(host,taxonomy))
    out.update({name:(taxonomy,taxonomy+.5*correction) for name,correction in fix.items()})
    np.testing.assert_allclose(lag.person_center((func_main-technical_main)[:,None],d),0.,atol=1e-9,rtol=0)
    return out,offset


def freeze(args):
    raw_path = args.source_data/"oral_pathways_TRE_ONLY.npz"
    sensor_path = args.source_data/"meal_devices_TRE_ONLY.parquet"
    receipt = args.source_data/"function_lock.json"
    lock = json.loads(receipt.read_bytes())
    check = dict(matrix_sha256=raw_path,identity_sha256=sensor_path,meal_cache_sha256=args.cache,
                 source_code_sha256=HERE/"function_sources.py")
    if any(prior.digest(path)!=lock[key] for key,path in check.items()):
        raise ValueError("The input array or source code changed")
    d,w20,_,w20_receipt = history.combined_inputs(args)
    if w20_receipt["feature_sha256"]!=lock["w20_features_sha256"]:
        raise ValueError("The reserved meal features changed")
    devices = pd.read_parquet(sensor_path)
    labels = [PID,FAMILY,DAY,"role"]
    pd.testing.assert_frame_equal(d[labels],devices[labels])
    d = read_development_outcomes(args,d).assign(device=devices.device,quarter=devices.quarter)
    early = d.role.eq("early").to_numpy(bool)
    people = main_effect.get_people(d)
    matrices,taxa,_,_=prior.verify_and_load(args.project,people,prior.digest)
    _,_,pcs,pc_support,_ = main_effect.substrate(args.project,people,people[PID].isin(d.loc[early,PID]),matrices,taxa)
    old_base,design,_,row = lag.meal_baseline(d,early,people,pcs,pc_support)
    source = args.prior_micro/"predictions_TRE_ONLY.parquet"
    columns = prior.IDENTITY+[prior.MAIN]
    if prior.digest(source)!=main_effect.PRIOR_PREDICTION_SHA:
        raise ValueError("Prior locked meal model changed")
    prior_model = pd.read_parquet(source,columns=columns)
    pd.testing.assert_frame_equal(w20[prior.IDENTITY],prior_model[prior.IDENTITY])
    np.testing.assert_allclose(old_base[d.role.eq("w20")],prior_model[prior.MAIN],atol=1e-8,rtol=0)
    _,static,_,_,_,state,_,diet,_ = prior.context_features(d,early)
    raw = np.load(raw_path,allow_pickle=False)
    np.testing.assert_array_equal(people[PID],raw["pid"])
    keep = raw["available"][row]&pc_support[row]
    d = d.loc[keep].reset_index(drop=True)
    row = row[keep]
    train = d.role.ne("w20").to_numpy(bool)
    p_train = people[PID].isin(d.loc[train,PID]).to_numpy(bool)
    enc = encode(raw,p_train)
    pathway = {key:value[row] for key,value in enc.items()}
    tech = tech_depth(raw["technical"],p_train)[row]
    models,offset = model_suite(d,train,static[keep],pcs[row],pathway,tech,design[keep],state[keep],diet[keep],old_base[keep])
    lines = []
    ids = prior.IDENTITY+["device","quarter"]
    held = d.loc[~train,ids].copy()
    cells = d.loc[train].groupby(["device","quarter"])[FAMILY].nunique()
    hold_cell = pd.MultiIndex.from_frame(held[["device","quarter"]])
    validation_counts = held.groupby(["device","quarter"])[FAMILY].nunique().reindex(hold_cell).to_numpy()
    in_common = (cells.reindex(hold_cell,fill_value=0).to_numpy()>=20)&(validation_counts>=20)
    for name,(r,p) in models.items():
        if not np.isfinite(np.column_stack([r,p])).all():
            raise ValueError("A comparison has a nonfinite prediction")
        lines.append(held.assign(model=name,common_support=in_common,
                                 **{BASE:old_base[keep][~train],HOST:r[~train],MICRO:p[~train]}))
    out = args.work/"function_predictions_TRE_ONLY.parquet"
    pd.concat(lines,ignore_index=True).to_parquet(out,index=False)
    prior.write_json(args.work/"prediction_lock.json",dict(
        prediction_sha256=prior.digest(out),code_sha256=prior.digest(Path(__file__)),source_lock_sha256=prior.digest(receipt),
        w20_features_sha256=lock["w20_features_sha256"],original_static_verified=True,
        development_role_counts=d.loc[train].groupby("role").agg(people=(PID,"nunique"),
                   families=(FAMILY,"nunique"),meals=(DAY,"size")).to_dict("index"),
        device_offsets_mg_dl=offset,reserved_families=int(held[FAMILY].nunique()),reserved_meals=len(held),
        common_support_families=int(held.loc[in_common,FAMILY].nunique()),reserved_target_read=False,
        comparison_primary=PRIMARY,conditional_device_support="20 training and 20 held families per device-quarter",
    ))
    print("FUNCTION_PREDICTIONS_FROZEN",held[FAMILY].nunique(),len(held),int(in_common.sum()),flush=True)


def run():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("project","cache","features","validated","discovery-context","prior-micro","source-data","work"):
        p.add_argument("--"+key,type=Path,required=True)
    args = p.parse_args()
    if args.work.resolve().is_relative_to(HERE.parents[1]):
        p.error("Keep personal meal forecasts inside the private TRE")
    args.work.mkdir(mode=0o700,parents=True,exist_ok=False)
    source_check()
    freeze(args)


if __name__=="__main__":
    run()
