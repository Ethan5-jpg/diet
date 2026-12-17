"""Distinguish stable between-person covariance and paired within-person shifts.

The second stool was collected AFTER the second blood draw. It cannot be
a mediator of that draw. Its role here is to distinguish a shared average
from co-movement over both visits. Standardize the two assays jointly within
each measurement type. Compare partial correlations at corresponding dates,
across visits, between participant means and between paired differences.
Resample intact families with all measurements, including both assays and
both stools. Hold the original externally trained projections fixed.
    python -B profiles/serum_coupling.py
"""
from pathlib import Path
import os
import sweep as s
import serum_forward as m
import serum_intervals as b
import serum_sensitivity as a
import serum_acquisition as aq
import numpy as np
import pandas as pd
from inventory import WORK, FAM, KEY, raw, read, check, sha, write
from paths import clipped, zscore

OUT=WORK/"serum_coupling"
SEED=959049
DRAWS=4999
SPECS=("basic","adjusted","unclipped","rank")
MAIN=("between","within","between_minus_within","forward_minus_reverse")


def harmonize(z,mode):
    check(z.ndim==2 and z.shape[1]==2 and np.isfinite(z).all(),"paired input")
    v=z.astype(float,copy=True)
    if mode=="rank":
        v=pd.Series(z.ravel()).rank().to_numpy().reshape(z.shape)
    elif mode!="unclipped":
        v=np.clip(v,*np.quantile(v,[.01,.99]))
    v-=v.mean(axis=0)
    sd=v.std(ddof=1)
    check(sd>1.e-10,"pair variance")
    return v/sd


def cor(x,y):
    denom=np.linalg.norm(x)*np.linalg.norm(y)
    check(denom>1.e-12,"correlation variance")
    return float(x@y/denom)


def decompose(z):
    """z contains residual M0,M1,Y0,Y1. Keep cross-terms in directed contrasts."""
    u,v,x,y=z.T
    mean_m,mean_y=(u+v)/2,(x+y)/2
    dm,dy=v-u,y-x
    between=cor(mean_m,mean_y)
    within=cor(dm,dy)
    forward=cor(u,y)
    reverse=cor(v,x)
    # Mean of two matched cross-products equals the sum of the components.
    total=(u@x+v@y)/2/len(z)
    stable=(mean_m@mean_y)/len(z)
    diff=dm@dy/4/len(z)
    check(np.isclose(stable+diff,total),"covariance partition")
    return dict(between=between,within=within,between_minus_within=between-within,
                initial=cor(u,x),returning=cor(v,y),forward=forward,reverse=reverse,
                forward_minus_reverse=forward-reverse,mean_cov=float(stable),
                shift_cov=float(diff),average_cov=float(total),
                retest_m=cor(u,v),retest_y=cor(x,y),
                gut_predicts_difference=cor(u,dy),serum_predicts_difference=cor(x,dm))


def contrasts(c,data,mode="basic"):
    x=zscore(clipped(data[:,0]))
    if mode=="rank":
        x=zscore(pd.Series(data[:,0]).rank().to_numpy())
    elif mode=="unclipped":
        x=zscore(data[:,0])
    m0=harmonize(data[:,1:3],mode)
    y=harmonize(data[:,3:5],mode)
    u=b.residual(np.column_stack([c,x]),np.column_stack([m0,y]))
    out=decompose(u)
    v=b.residual(c,np.column_stack([x,m0,y]))
    out["x_mean_gut"]=cor(v[:,0],v[:,1:3].mean(axis=1))
    out["x_delta_gut"]=cor(v[:,0],v[:,2]-v[:,1])
    out["x_mean_serum"]=cor(v[:,0],v[:,3:].mean(axis=1))
    out["x_delta_serum"]=cor(v[:,0],v[:,4]-v[:,3])
    return out


def prepare():
    t,_,_,parts=m.locked()
    t["second"]=m.project(t,parts[6],parts[7],m.co.AWAY)
    keep=m.selected(t)&t.second.notna()&t.gut2_date.gt(t.y1)
    v=a.enrich(t.loc[keep]).dropna(subset=a.SIZE)
    z=read(raw("lipid"),KEY+["collection_date","collection_timestamp"],v)
    hrs=aq.hours(v,z.loc[z.cohort.eq("10k")]).to_numpy(float)-10.
    delta=np.column_stack([(v.gut_date-v.y0).dt.days,(v.gut2_date-v.y1).dt.days])/30.
    check(np.all(delta>0) and v.gut_date.lt(v.y1).all(),"timing")
    control=a.designs(v)
    full=np.column_stack([control["combined"],delta,hrs,v.cover0,v.cover1])
    data=v[["x_predicted","micro","second","serum0","serum1"]].to_numpy(float)
    designs={k:control["basic"] if k=="basic" else full for k in SPECS}
    days=np.median(30.*delta,axis=0)
    return designs,data,pd.factorize(v[FAM])[0],days


def run(c,data,g,key,draws=DRAWS):
    rng=np.random.default_rng(SEED)
    sample=b.resampler(g)
    point=contrasts(c,data,key)
    cube=np.empty((draws,len(point)))
    for j in range(draws):
        i=sample(rng)
        cube[j]=list(contrasts(c[i],data[i],key).values())
    out=b.summary(point,cube)
    for k in MAIN:
        p=.025/(len(SPECS)*len(MAIN))
        out[k]["sim"]=np.quantile(cube[:,list(point).index(k)],[p,1-p]).tolist()
    return out


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=b.OUT/"estimates.json"
    ref=s.get(parent)
    check(ref["code"]==sha(Path(b.__file__)),"timing version")
    designs,data,g,days=prepare()
    old=ref["values"]["two_stools"]
    check(len(data)==old["n"] and int(g.max()+1)==old["families"],"paired sample")
    print("MATCH",len(g),g.max()+1,days)
    rows={}
    for key in SPECS:
        row=run(designs[key],data,g,key)
        rows[key]=row
        for k,v in row.items():
            if k in MAIN or key in ("basic","adjusted"):
                print(key,k,round(v["value"],6),np.round(v["limits"],6),np.round(v.get("sim",[]),6))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),timing=sha(Path(aq.__file__)),
                    n=len(g),nf=int(g.max()+1),days=days.tolist(),rows=rows,draws=DRAWS,seed=SEED))
    print("SERUM COUPLING VERIFIED",sha(dest))


if __name__=="__main__":
    main()
