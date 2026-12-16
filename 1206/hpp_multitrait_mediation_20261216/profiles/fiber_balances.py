"""Stability of short microbial balances selected using training diet alone.

Recompute prevalence, exposure weights and the signed top-k sets every draw.
Resample training and evaluation families separately, with a shared evaluation
draw across the repeated stools and the comparison panels. The assay profile
definitions remain fixed. Quantiles assess post-selection stability.
    python -B profiles/fiber_balances.py
"""
from pathlib import Path
import os
import time
import sweep as s
import fiber_constraints as q
import fiber_deltas as dx
import fiber_forward as f
import fiber_resolution as res
import fiber_taxa as tax
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from paths import zscore, clipped, orthogonal
from scores import EPS, confounders
from transfer import second, ridge_weights
from refit import resample

OUT=WORK/"fiber_balances"
SEED=326529
DRAWS=1999
K=res.K
PANELS=("extended","stool_full","stool_past_dxa","stool_change","diary_past_dxa")


def selected(data,idx):
    logs,observed,design,fiber=data
    counts=np.bincount(idx,minlength=len(fiber)).astype(np.float32)
    present=np.flatnonzero(observed@counts>=.10*len(idx))
    raw=logs[np.ix_(present,idx)].T
    z=raw-raw.mean(1,keepdims=True)
    weight=ridge_weights(z,fiber[idx],design[idx])*z.std(0)
    limit=max(K)
    order=np.argsort(weight,kind="stable")
    check(weight[order[limit-1]]<0<weight[order[-limit]],"sign support")
    return np.stack([present[order[-limit:][::-1]],present[order[:limit]]])


def scores(logs,features):
    w=logs[:,features[0]]-logs[:,features[1]]
    return np.column_stack([w[:,:k].mean(axis=1) for k in K])


def overlap(base,new,k):
    identical=0
    for first,last in zip(base,new,strict=True):
        identical+=len(set(first[:k])&set(last[:k]))
    return identical/(2.*k)


def bundle():
    d,cal,tr,ev,ab,_=f.input_data()
    jobs,x,_,spec=q.assessments(d,cal,tr,ev,ab)
    _,names=s.abundance(d)
    rep=dx.rpt.visits(d.loc[d.r_ordered.eq(True)].copy()).dropna(subset=dx.MORE)
    u=dx.separated(d.loc[tr],rep)
    t=d.loc[tr]
    first=np.log(ab+EPS)
    learn=(np.ascontiguousarray(first[tr].T),np.ascontiguousarray((ab[tr]>0).T,dtype=np.float32),
           confounders(t,np.ones(len(t),bool)),t.fiber.to_numpy(float))
    diff=np.log(second(u,names)+EPS)-first[d.index.get_indexer(u.index)]
    joined=pd.concat([d.loc[ev,FAM],u[FAM]])
    gg,units=pd.factorize(joined)
    visits=(diff,dx.repeat_design(u)[2],u.d_fiber.to_numpy(float))
    data=learn,pd.factorize(t[FAM])[0],first[ev],gg,jobs,x,visits
    return data,names,spec


def evaluate(data,iteration):
    train,ga,logs,gb,jobs,food,visits=data
    rng=np.random.default_rng(np.random.SeedSequence([SEED,iteration]))
    def take(groups):
        return resample(groups,rng) if iteration else np.arange(len(groups))
    features=selected(train,take(ga))
    j=take(gb)
    use=j[j<len(logs)]
    repeated=j[j>=len(logs)]-len(logs)
    info={}
    m=scores(logs,features)
    diff,c,x=visits
    cov=orthogonal(c[repeated])
    raw=zscore(clipped(np.column_stack([x[repeated],scores(diff,features)[repeated]])))
    v=raw-cov@(cov.T@raw)
    beta=v[:,0]@v[:,1:]/(v[:,0]@v[:,0])
    for k,b in zip(K,beta,strict=True):
        info["within."+str(k)]=float(b)
    for name in PANELS:
        lookup,c,y,keys=jobs[name]
        pick=use[lookup[use]>=0]
        pos=lookup[pick]
        xs=zscore(clipped(np.column_stack([food[pick],m[pick]])))
        ab,_,_=q.regression(c[pos],xs,y[pos])
        for col,key in enumerate(keys):
            for i,k in enumerate(K):
                info[".".join([name,key,str(k)])]=float(ab[i,col])
    return info,features


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=tax.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(tax.__file__)),"input version")
    data,names,meta=bundle()
    point,features=evaluate(data,0)
    reported=s.get(res.OUT/"estimates.json")["panels"]
    for key,value in point.items():
        if key.startswith("within."):
            continue
        group,name,k=key.split(".")
        expected=reported[group]["tests"]["contrast"+k][name]["ab"]
        check(abs(value-expected)<1.e-8,"original balance")
    print("TRAIN",len(data[1]),"repeat",len(data[-1][2]),"fits",len(point))
    start=time.monotonic()
    dist=np.empty((DRAWS,len(point)))
    counts=np.zeros((len(K),2,len(names)),int)
    keep=np.zeros((DRAWS,len(K)))
    for i in range(DRAWS):
        out,top=evaluate(data,i+1)
        check(list(out)==list(point),"order")
        dist[i]=list(out.values())
        for j,k in enumerate(K):
            keep[i,j]=overlap(features,top,k)
            for sign,values in enumerate(top):
                counts[j,sign,values[:k]]+=1
        if i+1 in (1,25,DRAWS) or (i+1)%250==0:
            print("SAMPLES",i+1,round(time.monotonic()-start,1))
    check(np.isfinite(dist).all(),"sample stability")
    stability={}
    for j,k in enumerate(K):
        item={}
        for sign,tag in enumerate(("positive","negative")):
            item[tag]={names[col]:int(counts[j,sign,col]) for col in features[sign,:k]}
        item["fraction"]=float(keep[:,j].mean())
        item["interval"]=np.quantile(keep[:,j],[.025,.975]).tolist()
        item["frequent"]=int((counts[j]>=.75*DRAWS).sum())
        stability[str(k)]=item
        print("RETAIN",k,round(item["fraction"],4),item["interval"],item["frequent"])
    rows={}
    for (name,est),vals in zip(point.items(),dist.T,strict=True):
        ci=np.round(np.quantile(vals,[.025,.975]),8).tolist()
        rows[name]=dict(value=round(est,8),interval=ci,negative=int((vals<0).sum()))
        print(name,"%+.4f [%+.4f,%+.4f] %d"%(est,*ci,rows[name]["negative"]))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),seed=SEED,draws=DRAWS,
                    stability=stability,profiles=meta,statistics=rows))
    print("BALANCES VERIFIED",sha(dest))


if __name__=="__main__":
    main()
