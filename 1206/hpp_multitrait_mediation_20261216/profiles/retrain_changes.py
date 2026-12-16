"""Check change in a frozen diet contrast against change in microbial score.

Vary the coding of uncertain UPF items from the lower to the upper bound.
Resample both discovery and evaluation families. Refit the diet scales,
taxon eligibility and microbial projections without using visit 2 labels.
Each person keeps both visits. These are tracking analyses of the first
link only, with no health outcome or third time point.
    python -B profiles/retrain_changes.py
"""
from pathlib import Path
import os
import time
import split_diet as split
import sweep as s
import resampling as r
import numpy as np
import pandas as pd
from scores import EPS,confounders
from paths import clipped,zscore,adjusted,orthogonal,family_test
from transfer import second
from inventory import WORK,FAM,check,sha,write

OUT=WORK/"retrain_changes"
CODING=("lower","upper")
MODELS=("simple","other_axis","nutrients","baseline")
FIELDS=["upf","upf_high","fiber"]
DRAWS=999
SEED=513900


def calibrate(training,first,later,ids):
    """One column of the microbial prediction target for each UPF definition."""
    x=[]
    changes=[]
    for j in [0,1]:
        values=training[:,[j,2]]
        unit=split.calibration(values[ids])
        x.append(split.axes(values,unit)[:,0])
        z0,z1=[split.axes(v[:,[j,2]],unit) for v in (first,later)]
        changes.append(np.column_stack([z1-z0,z0]))
    return np.column_stack(x),changes


def bundle(tr,d,base,first,last):
    check(tr.role.eq("discovery").all() and d.role.isin(s.EVAL).all()
          and tr.days.ge(6).all() and not set(tr[FAM])&set(d[FAM]),"family split")
    check((d["last"]<d.gut_date).all() and (d.gut_date<d.r_first).all()
          and (d.r_last<d.r_gut_date).all() and d.r_gap.ge(365).all(),"repeat order")
    check(len(base)==len(tr) and len(first)==len(last)==len(d),"visit sizes")
    c=confounders(tr,np.ones(len(tr),bool))
    logs=np.ascontiguousarray(np.log(np.vstack([base,first,last])+EPS).T)
    obs=np.ascontiguousarray((base>0).T,dtype=np.float32)
    x=tr[FIELDS].to_numpy(float)
    v0=d[FIELDS].to_numpy(float)
    v1=d[["r_"+k for k in FIELDS]].to_numpy(float)
    check(all(np.isfinite(v).all() and np.all(v[:,0]<=v[:,1]+1.e-6) for v in [x,v0,v1]),"UPF bounds")
    c0=np.column_stack([confounders(d,np.ones(len(d),bool)),d.holdout])
    h=d[split.SHIFT+["d_carb","d_protein","d_sodium"]].to_numpy(float)
    check(np.isfinite(h).all(),"change covariates")
    return (logs,obs,c,x,v0,v1,c0,h,pd.factorize(tr[FAM])[0],pd.factorize(d[FAM])[0])


def regress(c,dx,dm,groups=None):
    q=orthogonal(c)
    v=np.column_stack([dx,dm])
    x,y=(v-q@(q.T@v)).T
    ss=x@x
    check(ss>1.e-8,"no dietary contrast")
    b=x@y/ss
    if groups is None:
        return float(b),None
    w=x*(y-b*x)/ss
    p,se,_=family_test(b,w[:,None],groups,int(groups.max()+1),q.shape[1]+1)
    return float(b),dict(p=float(p[0]),se=float(se[0]))


def sample(data,rep):
    logs,obs,c,x,v0,v1,c0,h,g0,g1=data
    rng=np.random.default_rng(np.random.SeedSequence([SEED,rep]))
    def draw(g):
        return r.resample(g,rng) if rep else np.arange(len(g))
    ids=draw(g0)
    which=draw(g1)
    labels,changes=calibrate(x,v0,v1,ids)
    out=np.arange(len(x),len(x)+2*len(v0))
    new,ntaxa=r.ridge(logs,obs,c,labels,ids,out)
    m0,m1=np.split(new,2)
    a=clipped(h[which])
    core=np.column_stack([c0[which],a[:,:len(split.SHIFT)]])
    other=a[:,len(split.SHIFT):]
    estimates,details={},{}
    for i,name in enumerate(CODING):
        y=np.column_stack([changes[i],m1[:,i]-m0[:,i],m0[:,i]])
        v=zscore(clipped(y[which]))
        extra=np.column_stack([core,v[:,1]])
        full=np.column_stack([extra,other])
        prior=np.column_stack([full,v[:,[2,3,5]]])
        for key,cov in zip(MODELS,[core,extra,full,prior],strict=True):
            k=name+"/"+key
            estimates[k],details[k]=regress(cov,v[:,0],v[:,4],None if rep else g1)
    return estimates,details,ntaxa


def summarize(observed,details,draws):
    check(len(observed)==len(MODELS)*len(CODING) and np.isfinite(draws).all(),"fit completeness")
    v=np.asarray(list(observed.values()))
    se=draws.std(0,ddof=1)
    check(se.min()>1.e-12,"bootstrap support")
    crit=float(np.quantile(np.abs((draws-v)/se).max(1),.95,method="higher"))
    out={}
    ps=adjusted([details[k]["p"] for k in observed])
    for i,k in enumerate(observed):
        z=draws[:,i]
        out[k]=dict(estimate=float(v[i]),**details[k],holm=float(ps[i]),
                    range=np.quantile(z,[.025,.5,.975]).tolist(),positive=float(np.mean(z>0)),
                    joint=[float(v[i]+a*se[i]) for a in (-crit,crit)])
    diff={}
    for i,k in enumerate(MODELS):
        j=i+len(MODELS)
        diff[k]=dict(lower_minus_upper=float(v[i]-v[j]),
                     range=np.quantile(draws[:,i]-draws[:,j],[.025,.5,.975]).tolist())
    return dict(results=out,contrast=diff,critical=crit)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=split.OUT/"estimates.json"
    prior=s.get(parent)
    check(prior["code"]==sha(Path(split.__file__)) and
          s.check_dirs()==s.get(s.SAVETO/"checks.json")["code"],"parent version")
    z=s.joined()
    tr=z.loc[z.role.eq("discovery")&z.days.ge(6)]
    d=split.repeated.visits(z.loc[z.role.isin(s.EVAL)&z.r_ordered].copy())
    d=d.dropna(subset=["d_carb","d_protein","d_sodium"])
    check(len(tr)==prior["training"] and len(d)==prior["within"]["n"],"same people")
    ab,names=s.abundance(z)
    data=bundle(tr,d,ab[z.index.get_indexer(tr.index)],ab[z.index.get_indexer(d.index)],second(d,names))
    original,details,_=sample(data,0)
    for k,u in prior["within"]["results"].items():
        label="lower/"+k
        check(abs(original[label]-u["slope"])<1.e-8 and abs(details[label]["p"]-u["p"])<1.e-8,
              "original change slope")
    print("VISITS",len(tr),len(d),d[FAM].nunique(),original,flush=True)
    start=time.monotonic()
    draws,counts=[],[]
    for rep in range(1,DRAWS+1):
        est,_,n=sample(data,rep)
        draws.append([est[k] for k in original])
        counts.append(n)
        if rep in (10,DRAWS) or rep%200==0:
            print("PAIRED REFITS",rep,round(time.monotonic()-start,1),flush=True)
    result=summarize(original,details,np.array(draws))
    for k,u in result["results"].items():
        print("%-21s %+.5f H%.4g [%+.5f,%+.5f,%+.5f] positive%.3f joint[%+.5f,%+.5f]"%
              (k,u["estimate"],u["holm"],*u["range"],u["positive"],*u["joint"]))
    for k,u in result["contrast"].items():
        print("CODING",k,"%+.5f [%+.5f,%+.5f,%+.5f]"%(u["lower_minus_upper"],*u["range"]))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),resampling=sha(Path(r.__file__)),
                    training=len(tr),n=len(d),families=int(d[FAM].nunique()),draws=DRAWS,seed=SEED,
                    support=[min(counts),max(counts)],**result))
    print("RETRAIN VERIFIED",sha(dest))


if __name__=="__main__":
    main()
