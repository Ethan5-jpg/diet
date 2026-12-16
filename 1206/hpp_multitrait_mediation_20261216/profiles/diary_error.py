"""Sensitivity of paired component paths to diary imprecision.

Contrast a rise in UPF with a fall in fibre density per SD, holding the
other intake constant. Refit all score weights in each family draw.
For two equal-length diary blocks A,B let U=(A+B)/2 and D=(A-B)/2.
Under independent replicate errors uncorrelated with the latent intakes,
scores, covariates and outcomes, Cov(U)-Cov(D) estimates the true intake
covariance. Retain within-block error covariance between the foods.
Real changes or correlated reporting errors may invalidate this scenario.
No diary error model is used for training. Eligibility, folds and assay
lists are fixed. Neither internal panel provides external validation.
    python -B profiles/diary_error.py
"""
from pathlib import Path
import os
import time
import sweep as s
import contrast_boot as cb
import components as co
from diary import splits
from features import load
from inventory import WORK,PID,check,sha,write
from paths import clipped,zscore,orthogonal
import numpy as np
import pandas as pd

OUT=WORK/"diary_error"
ORDERS=("chronological","alternating")
SEED=682385
DRAWS=999
MEASURES=("first","lipid","cgm")


def blocks(d,daily):
    check(d.index.is_unique and not daily.duplicated([PID,"date"]).any(),"duplicate diary")
    both=[]
    upper=daily.drop(columns="UPF_lower_pp").rename(columns={"UPF_upper_pp":"UPF_lower_pp"})
    for order in ORDERS:
        cols=[]
        for page in (daily,upper):
            a=splits(page,order).reindex(d.index)
            check(a.notna().all(1).equals(d.days.ge(6)),"split alignment")
            cols.append(np.stack([a[["upf_"+i,"fiber_"+i]].to_numpy(float)*[1.,-1.]
                                  for i in ("A","B")],axis=1))
        z=np.stack(cols,axis=1)
        valid=d.days.ge(6).to_numpy()
        check(np.all(z[valid,0,:,0]<=z[valid,1,:,0]+1.e-6) and
              np.array_equal(z[valid,0,:,1],z[valid,1,:,1]),"diary definitions")
        both.append(z)
    return np.stack(both,axis=1)


def solve(gram,units):
    """Two first paths, two shared second paths. Columns are first, lipid, CGM."""
    if units.min()<=0 or np.linalg.eigvalsh(gram).min()<=1.e-9:
        return np.full((2,3),np.nan)
    first=np.linalg.solve(gram[:2,:2],gram[:2,2])*np.sqrt(units)
    last=np.linalg.solve(gram[:3,:3],gram[:3,3:])[2]
    return first[:,None]*np.r_[1.,last]


def moment(q,left,right,end):
    """No block-wise clipping. Correct marginal and conditional exposure variances."""
    avg=(left+right)/2
    delta=(left-right)/2
    sc=avg.std(0,ddof=1)
    check(sc.min()>1.e-9 and left.shape==right.shape==(len(q),2),"diary variation")
    u=zscore(avg)
    dev=(delta-delta.mean(0))/sc
    v=np.column_stack([u,end,dev])
    v-=q@(q.T@v)
    g=v.T@v/(len(v)-1)
    raw=g[:5,:5].copy()
    adj=raw.copy()
    adj[:2,:2]-=g[5:,5:]
    ratios=adj.diagonal()[:2]/raw.diagonal()[:2]
    units=1-dev.var(0,ddof=1)
    observed=solve(raw,np.ones(2))
    check(np.isfinite(observed).all(),"unadjusted regression")
    return observed,solve(adj,units),np.r_[ratios,units]


def draw(data,diary,rep):
    micro,raw,train,hold,_,_,valid,test,group,roles=data
    rng=np.random.default_rng(np.random.SeedSequence([SEED,rep]))
    def resample(g):
        return cb.r.resample(g,rng) if rep else np.arange(len(g))
    ids=resample(group)
    n=len(group)
    traits,_=cb.fit_microbe(*micro,ids)
    v,w=[cb.transform(t,ids) for t in raw]
    take=valid[ids]
    sel=ids[take]
    sets={}
    sizes={}
    complete=np.isfinite(diary).all(axis=(1,2,3,4))
    for role,(idx,g) in roles.items():
        ix=idx[resample(g)]
        full=ix[test[ix]]
        paired=full[complete[full]]
        check(len(paired)>100,"matched diary support")
        sets[role]=[(j,orthogonal(hold[j])) for j in (full,paired)]
        sizes[role]=[len(full),len(paired)]
    rows,diag={},{}
    for k,bound in enumerate(cb.c.BOUNDS):
        z=zscore(clipped(traits[:len(ids),k][take]))
        mix=np.column_stack([train[sel],z[:,:2]])
        left,right,_,_=cb.c.train(v[sel],w[sel],z[:,2],mix,[])
        scores=np.column_stack([traits[len(ids):,k,2],v[n:]@left[:,1],w[n:]@right[:,1]])
        for role,((j,q),(ix,q0)) in sets.items():
            key=role+"/"+bound
            diet=clipped(micro[-1][n+j][:,[k,2]]*[1.,-1.])
            end=zscore(clipped(scores[j]))
            rows[key+"/all"]=moment(q,diet,diet,end)[0]
            end=zscore(clipped(scores[ix]))
            for i,order in enumerate(ORDERS):
                tag=key+"/"+order
                a,b=diary[ix,i,k].transpose(1,0,2)
                rows[tag+"/observed"],rows[tag+"/adjusted"],diag[tag]=moment(q0,a,b,end)
    return rows,diag,sizes


def summary(point,diag,cube,reliability):
    """Joint family bands for all first-link and product differences, paired by draw."""
    estimates=np.stack(list(point.values()))
    good=np.isfinite(cube).all((1,2,3))
    check(cube.shape[1:]==estimates.shape==(20,2,3) and np.isfinite(reliability).all(),"draws")
    checks={}
    for j,(k,u) in enumerate(diag.items()):
        checks[k]=dict(point=u.tolist(),interval=np.quantile(reliability[:,j],[.025,.975],axis=0).T.tolist())
    counts={k:int(np.isfinite(cube[:,i]).all((1,2)).sum()) for i,k in enumerate(point)}
    result=dict(diagnostics=checks,valid=int(good.sum()),by_model=counts)
    if good.mean()<.99 or not np.isfinite(estimates).all():
        return result
    diff=estimates[:,1]-estimates[:,0]
    samples=cube[good,:,1]-cube[good,:,0]
    sd=samples.std(0,ddof=1)
    check(sd.min()>1.e-10,"spread")
    crit=float(np.quantile(np.abs((samples-diff)/sd).max((1,2)),.95,method="higher"))
    rows={}
    for j,key in enumerate(point):
        z=rows[key]={}
        for k,name in enumerate(MEASURES):
            z[name]=dict(components=estimates[j,:,k].tolist(),difference=float(diff[j,k]),
                         simultaneous=[float(diff[j,k]+u*sd[j,k]) for u in (-crit,crit)],
                         empirical=np.quantile(samples[:,j,k],[.025,.5,.975]).tolist(),
                         larger=int((samples[:,j,k]>0).sum()))
    result.update(results=rows,contrasts=diff.size,critical=crit)
    return result


def replay(point,meta,reference):
    for role in s.EVAL:
        u=reference["results"][role]
        for key in cb.c.BOUNDS:
            row="full/"+key+"/basic"
            check(meta[role][0]==u["details"][row]["n"],"full sample")
            for i,component in enumerate(co.COMPONENTS):
                ref=[u["paths"][row+"/"+name+"/"+component] for name in ("lipid","cgm")]
                vals=[ref[0]["a"],ref[0]["ab"],ref[1]["ab"]]
                check(np.allclose(point[role+"/"+key+"/all"][i],vals,rtol=1.e-8,atol=1.e-8),
                      "component replay")


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=co.OUT/"estimates.json"
    ref=s.get(parent)
    check(ref["code"]==sha(Path(co.__file__)) and s.check_dirs()==s.get(s.SAVETO/"checks.json")["code"],
          "source version")
    d=s.joined()
    d=d.loc[d.role.isin(s.EVAL)]
    data=cb.prepare()
    check(np.array_equal(d[cb.FIELDS].to_numpy(float),data[0][-1][-len(d):]),"participant order")
    diary=blocks(d,load("days.parquet"))
    point,diag,meta=draw(data,diary,0)
    replay(point,meta,ref)
    print("ALL COMPONENTS REPLAYED",meta,flush=True)
    for k,v in diag.items():
        print("RELIABILITY",k,np.round(v,4))
    start=time.monotonic()
    cases,reliabilities=[],[]
    for j in range(1,DRAWS+1):
        y,u,_=draw(data,diary,j)
        cases.append([y[k] for k in point])
        reliabilities.append([u[k] for k in diag])
        if j in (5,20,DRAWS) or j%100==0:
            print("FAMILY",j,round(time.monotonic()-start,1),flush=True)
    out=summary(point,diag,np.stack(cases),np.stack(reliabilities))
    print("COMPLETE DRAWS",out["valid"],out.get("contrasts"),out.get("critical"))
    for key,entry in out.get("results",{}).items():
        for label,r in entry.items():
            print("%-46s %+.5f %+.5f low-minus-upf%+.5f [%+.5f,%+.5f] count%d"%
                  (key+"/"+label,*r["components"],r["difference"],*r["simultaneous"],r["larger"]))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),resampling=sha(Path(cb.r.__file__)),
                    bootstrap_source=sha(Path(cb.__file__)),draws=DRAWS,seed=SEED,sizes=meta,**out))
    print("DIARY ERROR VERIFIED",sha(dest))


if __name__=="__main__":
    main()
