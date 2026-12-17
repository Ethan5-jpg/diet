"""Cluster sign score tests for correlated phenotypes and moderators.

Use one Rademacher sign per family for all endpoints, visits and markers.
The score vector under the restricted model is scaled to unit null variance.
Sum of squares addresses distributed effects, max a localized response.
The resampling is an asymptotic cluster multiplier approximation. Also keep
the ordinary CR1 estimate, interval, Holm and Benjamini-Hochberg results.
"""
import study_io as io
import interaction_stats as st
import numpy as np
import pandas as pd
from inventory import check
from paths import orthogonal

DRAWS=19999
SEED=521191


def score(c,x,m,y,g):
    q=orthogonal(np.c_[c,x,m])
    z=x*m
    r=z-q@(q.T@z)
    s=y-q@(q.T@y)
    weights=np.bincount(g,weights=r*s)
    norm=np.linalg.norm(weights)
    check(norm>1.e-12,"nonzero cluster score")
    b,u,*_=st.fit(c,np.c_[x,m,z],y,g)
    check(np.isclose(b[-1],r@s/(r@r)),"common slope")
    return st.interval(b[-1],u[:,-1]),weights/norm


def columns(a,values,model):
    # Each individual endpoint uses complete observed values on both dates
    # when paired. A missing assay contributes no score to the family vector.
    x,*mods=io.dosage(a.raw).T
    arrays=[]
    rows=[]
    for name,v in values.items():
        sel=np.isfinite(v).all(axis=1)
        g,labels=pd.factorize(a.groups[sel])
        if len(labels)<60 or np.min(v[sel].std(0))<1.e-9:
            continue
        y=np.clip(v[sel],*np.quantile(v[sel],[.01,.99]))
        y=(y-y.mean(axis=0))/y[:,-1].std(ddof=1)
        c=a.controls[model][sel]
        phases={"follow":(c,y[:,-1])}
        if y.shape[1]==2:
            phases.update(prior=(c,y[:,0]),change=(c,y[:,1]-y[:,0]),
                          conditioned=(np.c_[c,y[:,0]],y[:,1]))
        for key,m in zip(io.MARKERS,mods,strict=True):
            results={}
            for time,(design,resp) in phases.items():
                r,influence=score(design,x[sel],m[sel],resp,g)
                w=np.zeros(a.nf)
                w[labels]=influence
                arrays.append(w)
                rows.append(dict(trait=name,marker=key,phase=time,n=len(g),nf=len(labels),**r))
                results[time]=r
            st.check_clock(results)
    check(arrays,"assay coverage")
    return rows,np.column_stack(arrays)


def simulate(rows,arr,draws=DRAWS,seed=SEED):
    # Clock- and marker-specific tests plus global max across every column.
    keys=sorted({(r["phase"],r["marker"]) for r in rows})
    idx=[np.array([i for i,r in enumerate(rows) if (r["phase"],r["marker"])==k]) for k in keys]
    rng=np.random.default_rng(seed)
    stat=arr.sum(0)**2
    counts=np.ones(len(stat),int)
    local=np.ones(len(stat),int)
    overall=np.ones(len(stat),int)
    omni=np.ones((len(idx),2),int)
    for start in range(0,draws,384):
        sg=rng.integers(0,2,size=(min(384,draws-start),len(arr)),dtype=np.int8)*2.-1.
        vals=(sg@arr)**2
        counts+=(vals>=stat-1.e-12).sum(0)
        overall+=(vals.max(1)[:,None]>=stat-1.e-12).sum(0)
        for j,sel in enumerate(idx):
            block=vals[:,sel]
            largest=block.max(1)
            local[sel]+=(largest[:,None]>=stat[sel]-1.e-12).sum(0)
            omni[j,0]+=int((block.sum(1)>=stat[sel].sum()-1.e-12).sum())
            omni[j,1]+=int((largest>=stat[sel].max()-1.e-12).sum())
    check(np.all(overall>=local) and np.all(local>=counts),"nested tests")
    p=[r["p"] for r in rows]
    for i,(r,holm,q) in enumerate(zip(rows,io.adjusted(p),io.adjusted(p,"bh"),strict=True)):
        r.update(holm=float(holm),bh=float(q),sign=float(counts[i]/(draws+1)),
                 max_local=float(local[i]/(draws+1)),max_full=float(overall[i]/(draws+1)))
    out=[]
    for j,((time,key),ix) in enumerate(zip(keys,idx,strict=True)):
        winner=rows[ix[np.argmax(stat[ix])]]
        check(winner["max_local"]==omni[j,1]/(draws+1),"maximum")
        for k,method in enumerate(("sum","max")):
            out.append(dict(phase=time,marker=key,test=method,fields=len(ix),
                            top=winner["trait"],p=float(omni[j,k]/(draws+1))))
    return out
