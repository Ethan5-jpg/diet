"""Household score tests of lipid sets, allowing correlated outcomes.

All scores use their own complete pairs. Embed them in the same household
order before sign draws. The dense statistic is the mean squared score and
allows effects with opposite signs. The sparse statistic is the maximum
over single analytes, including both observed and calibrated exposures.
Symmetry of the restricted contributions is approximate.
"""
import gbase as g
import gserum as a
import gresample as r
from gbase import p,check
import numpy as np
import pandas as pd


def score_table(v,ys,keys,interaction):
    h0=p.groups(v["family"])
    out=[]
    names=[]
    for name in keys:
        k,lipid=name.split("|")
        y=ys[lipid]
        c,x,m,h,resp=a.model_input(v,k,y)
        take=np.isfinite(y).all(1)&v["x"][k].notna().to_numpy()
        w,labels=pd.factorize(h0[take])
        check(np.array_equal(w,h),"household order")
        ctl=np.c_[c,x,resp[:,0]]
        if interaction:
            ctl=np.c_[ctl,m]
            m=m*x[:,None]
        b=np.zeros((h0.max()+1,2))
        for j,key in enumerate(g.SPECIES):
            b[labels,j]=r.restricted(np.c_[ctl,m[:,1-j]],m[:,[j]],resp[:,1],h)[:,0]
            names.append(name+"|"+key)
        out.append(b)
    return np.hstack(out),names


def groups(names,by_class):
    idx={}
    for i,label in enumerate(names):
        k,lipid,j=label.split("|")
        group=p.lipid_sets.species("lipid:"+lipid) if by_class else "all"
        idx.setdefault(k+"|"+j+"|"+group,[]).append(i)
    return {k:v for k,v in idx.items() if len(v)>=4}


def plan(blocks):
    pos=np.concatenate(list(blocks.values()))
    sizes=np.array(list(map(len,blocks.values())))
    edge=np.cumsum(sizes)-sizes
    def compute(square):
        return np.add.reduceat(square[:,pos],edge,axis=1)/sizes
    return compute


def permutation(s,names,draws,seed):
    check(len(names)==s.shape[1] and np.allclose((s*s).sum(0),1.),"unit scores")
    plans=[u for u in (groups(names,False),groups(names,True)) if u]
    aggregators=[plan(block) for block in plans]
    target=np.square(s.sum(0))
    base=[fn(target[None,:])[0] for fn in aggregators]
    counts=[np.ones(len(x)) for x in base]
    rng=np.random.default_rng(seed)
    raw=np.ones(len(names))
    maximum=np.empty(draws)
    for start in range(0,draws,384):
        size=min(draws-start,384)
        v=2.*rng.integers(2,size=(size,len(s)),dtype=np.int8)-1.
        w=np.square(v@s)
        raw+=np.count_nonzero(w>=target-1.e-12,axis=0)
        maximum[start:start+size]=np.max(w,axis=1)
        for n,fn in enumerate(aggregators):
            counts[n]+=np.count_nonzero(fn(w)>=base[n]-1.e-12,axis=0)
    rows={}
    for blocks,obs,count in zip(plans,base,counts):
        for (k,ids),val,ct in zip(blocks.items(),obs,count):
            rows[k]=dict(n=len(ids),stat=float(val),p=float(ct/(draws+1)))
    return rows,raw/(draws+1),target,maximum


def tail(maximum,target):
    return (len(maximum)+1-np.searchsorted(np.sort(maximum),target-1.e-12))/(1+len(maximum))
