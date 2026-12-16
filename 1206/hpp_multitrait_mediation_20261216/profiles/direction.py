"""Time reversal diagnostic with family exclusion and repeated clinical assays.

Use a common SD of the two log measurements so the product for change is
exactly the difference of products. Retain both time directions. Re-estimate
diet scales and the gut model in 999 family resamples paired across endpoints.
The exposure is a contrast (UPF minus fibre, adjusted for their sum).
All measured families, including paired cases in discovery, are omitted
from each training fit. Exploratory reuse of the cohort remains.
    python -B profiles/direction.py
"""
from pathlib import Path
import os
import time
import sweep as s
import contrast_boot as cb
import contrast_time as ct
import time_panel as tp
import resampling as r
import numpy as np
import pandas as pd
from inventory import WORK,FAM,PID,check,write,sha
from scores import EPS,confounders
from paths import clipped,zscore
from phenotypes import distinct,read_clinical

OUT=WORK/"direction"
STAGES=("past","future","mean","change","forward","backward","asymmetry")
SETTINGS=("average","closest")
ROLES=("discovery",*s.EVAL)
SEED=608119
DRAWS=999


def contrasts(c,x,m,y):
    """An exposure SD and one common outcome unit for all seven contrasts."""
    v=clipped(y)
    scale=np.sqrt(v.var(0,ddof=1).mean())
    check(np.isfinite(v).all() and scale>1.e-8,"paired outcomes")
    a,b=((v-v.mean(0))/scale).T
    def path(w,t):
        return cb.regress(x,m,t,w)
    early,late,mean,diff=path(c,np.column_stack([a,b,(a+b)/2,b-a]))
    forward=path(np.column_stack([c,a]),b[:,None])[0]
    backward=path(np.column_stack([c,b]),a[:,None])[0]
    check(abs(late-early-diff)<1.e-9 and abs((early+late)*.5-mean)<1.e-9,"pair identity")
    return np.array([early,late,mean,diff,forward,backward,forward-backward]),float(scale)


def panels(data):
    d=data.loc[data["last"].lt(data.gut_date)]
    raw,cols=read_clinical(d,"blood")
    check(set(tp.ANALYTES)<=set(cols),"required blood tests")
    z=distinct(raw.dropna(subset=["date"]),[PID,"date"],tp.ANALYTES).reset_index()
    a,b=[tp.pairs(d,z,k) for k in (False,True)]
    check(a.index.equals(b.index) and all(a[k].equals(b[k]) for k in
         ("past_count","future_count","past_lag","future_lag")),"timing")
    test=d.loc[a.index]
    train=data.loc[data.role.eq("discovery")&~data[FAM].isin(test[FAM])]
    people=train.index.append(test.index)
    indices=data.index.get_indexer(people)
    check((indices>=0).all() and people.is_unique,"sample matching")
    ab=s.abundance(data)[0][indices]
    return train,test,ab,[a,b]


def bundle(train,test,ab,assays):
    check(train.role.eq("discovery").all() and test.role.isin(ROLES).all() and
          not set(train[FAM])&set(test[FAM]) and test.groupby(FAM).role.nunique().max()==1,
          "family exclusion")
    check(len(ab)==len(train)+len(test) and (test["last"]<test.gut_date).all(),"participants")
    check(len(assays)==len(SETTINGS) and all(t.index.equals(test.index) and
          t.past_lag.between(1,730).all() and t.future_lag.between(90,1095).all()
          for t in assays),"calendar")
    lab=np.stack([np.stack([a[["past_"+k,"future_"+k]].to_numpy(float)
                             for k in ct.ANALYTES],axis=1) for a in assays],axis=1)
    n=len(train)
    x=np.vstack([t[cb.FIELDS].to_numpy(float) for t in (train,test)])
    check(np.isfinite(lab).all() and np.isfinite(x).all() and (x[:,0]<=x[:,1]+1.e-6).all(),"values")
    base=confounders(train,np.ones(n,bool))
    cov=np.column_stack([confounders(test,np.ones(len(test),bool)),
                         *(test.role.eq(k).to_numpy(float) for k in s.EVAL)])
    groups=[]
    for k in ROLES:
        j=np.flatnonzero(test.role.eq(k).to_numpy())
        g,f=pd.factorize(test.iloc[j][FAM])
        check(len(f)>=2 and g.min()>=0,"role strata")
        groups.append((j,g))
    return (np.ascontiguousarray(np.log(ab+EPS).T),np.ascontiguousarray((ab[:n]>0).T,dtype=np.float32),
            base,x,cov,lab,pd.factorize(train[FAM])[0],groups)


def sample(data,rep):
    logs,obs,base,x,cov,lab,g0,groups=data
    n=len(base)
    rng=np.random.default_rng(np.random.SeedSequence([SEED,rep]))
    if rep:
        ids=r.resample(g0,rng)
        ix=np.concatenate([j[r.resample(g,rng)] for j,g in groups])
    else:
        ids=np.arange(n)
        ix=np.arange(len(cov))
    axes=cb.foods(x,ids)
    target=axes[:n,:,0]
    new,cols=r.ridge(logs,obs,base,target,ids,n+ix)
    rows,scales={},{}
    for k,bound in enumerate(cb.c.BOUNDS):
        xx,plus,m=zscore(clipped(np.column_stack([axes[n+ix,k],new[:,k]]))).T
        cc=np.column_stack([cov[ix],plus])
        for j,setting in enumerate(SETTINGS):
            for i,key in enumerate(ct.ANALYTES):
                u,sd=contrasts(cc,xx,m,lab[ix,j,i])
                scales[setting+"/"+key]=sd
                for name,y in zip(STAGES,u,strict=True):
                    rows["/".join((bound,setting,key,name))]=float(y)
    return rows,scales,cols


def summarize(original,draws):
    obs=np.asarray(list(original.values()))
    check(draws.shape[1]==len(obs)==len(STAGES)*len(SETTINGS)*len(ct.ANALYTES)*len(cb.c.BOUNDS)
          and np.isfinite(draws).all(),"complete distribution")
    scales=draws.std(0,ddof=1)
    check(scales.min()>1.e-10,"resampling variation")
    crit=float(np.quantile(np.abs((draws-obs)/scales).max(1),.95,method="higher"))
    out={}
    for j,(k,v) in enumerate(original.items()):
        out[k]=dict(point=v,percentiles=np.quantile(draws[:,j],[.025,.5,.975]).tolist(),
                    simultaneous=[float(v+t*scales[j]) for t in (-crit,crit)])
    return dict(results=out,critical=crit,comparisons=len(obs))


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=ct.OUT/"estimates.json"
    old=s.get(parent)
    check(old["code"]==sha(Path(ct.__file__)) and old["bootstrap_source"]==sha(Path(cb.__file__))
          and old["time_source"]==sha(Path(tp.__file__)) and s.check_dirs()==s.get(s.SAVETO/"checks.json")["code"],
          "analysis version")
    train,test,ab,assays=panels(s.joined())
    sizes=dict(training=len(train),paired=len(test),families=int(test[FAM].nunique()),
               roles={k:int(test.role.eq(k).sum()) for k in ROLES})
    check(sizes["families"]>=s.MIN_FAMILIES and train[FAM].nunique()>=s.MIN_TRAIN,"sample size")
    print("SEPARATE FAMILIES",sizes,flush=True)
    data=bundle(train,test,ab,assays)
    original,scales,_=sample(data,0)
    print("COMMON SD",scales,flush=True)
    start=time.monotonic()
    cases=[]
    for j in range(1,DRAWS+1):
        rows,_,_=sample(data,j)
        cases.append([rows[k] for k in original])
        if j in (10,DRAWS) or j%200==0:
            print("RETRAIN",j,round(time.monotonic()-start,1),flush=True)
    result=summarize(original,np.array(cases))
    for k,q in result["results"].items():
        print("%-33s %+.5f q[%+.5f,%+.5f,%+.5f] joint[%+.5f,%+.5f]"%
              (k,q["point"],*q["percentiles"],*q["simultaneous"]))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),resampling=sha(Path(r.__file__)),
                    draws=DRAWS,seed=SEED,sizes=sizes,scales=scales,**result))
    print("DIRECTION VERIFIED",sha(dest))


if __name__=="__main__":
    main()
