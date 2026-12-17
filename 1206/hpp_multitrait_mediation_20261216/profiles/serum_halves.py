"""Check split-half consistency of the measured serum profile at both draws.

Use the existing alternation of loadings within lipid class. Sum individual
contributions using fixed discovery scales including original mean imputation.
Do not reclip the aggregate, so both halves add to the complete profile.
Repeat with paired allocation flips to assess sensitivity to the partition.

The conditional consistency 1-var(A-B)/var(A+B) is descriptive. It equals
reliability under equal latent loadings and uncorrelated half errors. In the
cross-half calculation subtract the contrast covariance over time as well:
half-specific components may persist. Neither calculation identifies assay
precision. These are related molecules assessed on the same specimen.
    python -B profiles/serum_halves.py
"""
import os
from pathlib import Path
import sweep as s
import serum_species as sp
import serum_forward as m
import serum_persistence as prior
import serum_intervention as iv
import serum_intervals as b
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from paths import clipped, zscore

OUT=WORK/"serum_halves"
DRAWS=4999
NALT=200
SEED=983317


def allocations(names,weights,nalt=NALT):
    mask=sp.ls.partition(names,weights)["split1"]
    yield mask
    # Pair adjacent loadings within each class. Randomly switch which
    # member goes to the first half. Keep the unpaired terms unchanged.
    rng=np.random.default_rng(SEED)
    classes=np.array([sp.ls.species(k) for k in names])
    pairs=[]
    for label in sorted(set(classes)):
        idx=sorted(np.flatnonzero(classes==label),key=lambda j:(-abs(weights[j]),names[j]))
        pairs.extend(zip(idx[::2],idx[1::2]))
    a,d=np.array(pairs).T
    check((mask[a]!=mask[d]).all(),"balanced pairs")
    for _ in range(nalt):
        take=rng.integers(2,size=len(a)).astype(bool)
        v=mask.copy()
        v[a[take]]=mask[d[take]]
        v[d[take]]=mask[a[take]]
        yield v


def metrics(c,z,parts):
    # parts: serum 0 and 1 by complementary contributions A,B in last axis.
    x,u=zscore(clipped(z)).T
    v=parts.sum(axis=2)
    w=parts[:,:,0]-parts[:,:,1]
    sd=v[:,1].std(ddof=1)
    check(sd>1.e-9,"serum scale")
    e=b.residual(c,np.column_stack([x,u,v/sd,w/sd]))
    path=prior.residual_paths(e[:,:4])
    x,u=e[:,:2].T
    a=x@u/(x@x)
    mres=u-x*a
    r=e[:,2:]-np.outer(x,x@e[:,2:]/(x@x))-np.outer(mres,mres@e[:,2:]/(mres@mres))
    l,y,p,q=r.T
    c0=1.-p@p/(l@l)
    c1=1.-q@q/(y@y)
    check(min(p@p,q@q)>1.e-12,"half contrast variance")
    ac=p@q/np.sqrt((p@p)*(q@q))
    h=(l@l)-(p@p)
    h1=(y@y)-(q@q)
    between=l@y-p@q
    value=dict(initial=c0,later=c1,contrast_retest=ac,
               initial_correlation=np.corrcoef(l+p,l-p)[0,1],
               later_correlation=np.corrcoef(y+q,y-q)[0,1],
               prior=path["prior"],follow=path["follow"],change=path["change"],
               uncorrected=path["stool_combined"],persistence=path["persistence"],
               excess=c0*path["follow"]-path["persistence"]*path["prior"])
    if h>1.e-10 and h1>1.e-10 and between**2<h*h1:
        k=between/h
        value.update(cross_persistence=k,cross_shift=path["follow"]-path["prior"]*k)
    if c0>path["partial_r2"]:
        value.update(independent_shift=prior.corrected(path,c0))
    return value


def summarize(point,rows):
    out={}
    names=list(dict.fromkeys([*point,"cross_persistence","cross_shift","independent_shift"]))
    for k in names:
        v=np.array([r[k] for r in rows if k in r])
        check(np.isfinite(v).all(),"nonfinite estimate")
        out[k]=dict(value=float(point[k]) if k in point else None,valid=len(v),
                    limits=np.quantile(v,[.025,.5,.975]).tolist() if len(v)>=30 else None)
    return out


def study(c,z,y,g,masks,draws=DRAWS):
    # Preserve each subject's full contribution, including zero for any
    # missing feature, using the original discovery imputation.
    def split(mask):
        return np.stack([y[:,:,mask].sum(-1),y[:,:,~mask].sum(-1)],axis=2)
    data=split(masks[0])
    point=metrics(c,z,data)
    sample=b.resampler(g)
    rng=np.random.default_rng(SEED+1)
    rows=[]
    for _ in range(draws):
        i=sample(rng)
        rows.append(metrics(c[i],z[i],data[i]))
    others=[metrics(c,z,split(mask)) for mask in masks[1:]]
    return dict(boot=summarize(point,rows),partitions=summarize(point,others))


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=prior.OUT/"estimates.json"
    other=sp.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(prior.__file__)) and
          s.get(other)["code"]==sha(Path(sp.__file__)),"assay methods")
    t,waves,_,parts=m.locked()
    v=iv.a.enrich(t.loc[iv.strict(t)]).dropna(subset=iv.a.SIZE)
    recipe=parts[8][("lipid","fiber")]
    masks=list(allocations(recipe[0],recipe[2]))
    y=sp.class_parts([w.loc[v.index] for w in waves],recipe)[2]
    check(np.allclose(y.sum(-1),v[["serum0","serum1"]].to_numpy(float)),"serum reconstruction")
    z=v[["x_predicted","micro"]].to_numpy(float)
    g,f=pd.factorize(v[FAM])
    check(len(v)==s.get(parent)["n"] and len(f)==s.get(parent)["nf"],"paired sample")
    print("HALVES",len(v),len(f),masks[0].sum(),(~masks[0]).sum())
    rows={}
    for key in ("scheduled","size"):
        rows[key]=study(iv.design(v,key),z,y,g,masks)
        for k,r in rows[key]["boot"].items():
            q=rows[key]["partitions"][k]
            fmt=lambda a:np.round(a,6) if a is not None else None
            print(key,k,fmt(r["value"]),r["valid"],fmt(r["limits"]),q["valid"],fmt(q["limits"]))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),species=sha(other),
                    rows=rows,n=len(g),nf=len(f),draws=DRAWS,seed=SEED,alternatives=NALT))
    print("SERUM HALVES VERIFIED",sha(dest))


if __name__=="__main__":
    main()
