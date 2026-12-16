"""Family bootstrap and repeat-stool timing contrasts on actual paired assays.

Keep fitted discovery directions fixed. Resample evaluation families, reclip
and rescale, and recompute both paths jointly. A second stool collected
after the later blood draw is a temporal comparator. Its fit can reflect a
persistent association or reverse timing and is never a forward mediation.
    python -B profiles/serum_intervals.py
"""
from pathlib import Path
import os
import sweep as s
import serum_forward as m
import numpy as np
import pandas as pd
from paths import clipped,zscore,orthogonal
from inventory import FAM, WORK, sha, check, write

OUT=WORK/"serum_intervals"
SEED=730982
DRAWS=9999


def resampler(g):
    order=np.argsort(g,kind="stable")
    counts=np.bincount(g)
    edges=np.cumsum(counts)-counts
    check((counts>0).all(),"family order")
    def draw(rng):
        block=rng.integers(len(edges),size=len(edges))
        sizes=counts[block]
        i=np.arange(sizes.sum())+np.repeat(edges[block]-(np.cumsum(sizes)-sizes),sizes)
        return order[i]
    return draw


def residual(c,v):
    q=orthogonal(c)
    return v-q@(q.T@v)


def path(x,z,y):
    a=x@z/(x@x)
    u=z-x*a
    b=u@y/(u@u)
    total=x@y/(x@x)
    return a,b,a*b,total


def effects(c,v):
    # Columns in v are the exposure, one or two stools and the two serum assays.
    z=zscore(clipped(v[:,:-2]))
    y=m.scaled(v[:,-2:])
    r=residual(c,np.column_stack([z,y]))
    t=residual(np.column_stack([c,y[:,0]]),np.column_stack([z,y[:,1]]))
    d={}
    for j,tag in enumerate(("","late_")[:z.shape[1]-1],1):
        a,b,ab,total=path(r[:,0],r[:,j],r[:,-2:])
        a0,b0,ab0,_=path(t[:,0],t[:,j],t[:,-1])
        d.update({tag+k:v for k,v in dict(
            a=a,b=b[1],prior=ab[0],follow=ab[1],change=ab[1]-ab[0],
            a0=a0,b0=b0,conditioned=ab0,outcome_adjusted=a*b0,
            total=total[1],direct=total[1]-ab[1]).items()})
    if z.shape[1]>2:
        for k in ("b","follow","b0","conditioned","change"):
            d["earlier_minus_later_"+k]=d[k]-d["late_"+k]
        # Compare standardized cross-lagged coefficients with autoregression.
        raw=np.column_stack([z[:,1:],zscore(y)])
        u=residual(np.column_stack([c,z[:,0]]),raw)
        coef=np.linalg.lstsq(u[:,[0,2]],u[:,[1,3]],rcond=None)[0]
        d.update(forward_lag=coef[0,1],reverse_lag=coef[1,0],
                 lag_difference=coef[0,1]-coef[1,0],
                 microbial_persistence=coef[0,0],serum_persistence=coef[1,1])
    return d


def summary(point,draws):
    check(np.isfinite(draws).all(),"bootstrap estimates")
    out={}
    for (k,v),row in zip(point.items(),draws.T,strict=True):
        out[k]=dict(value=float(v),limits=np.quantile(row,[.025,.5,.975]).tolist(),
                    positive=int((row>0).sum()))
    return out


def compute(t,both=False,draws=DRAWS):
    names=["x_predicted","micro"]+(["second"] if both else [])+["serum0","serum1"]
    data=t[names].to_numpy(float)
    c=m.covariates(t)
    g,fam=pd.factorize(t[FAM])
    out=dict(n=len(t),families=len(fam))
    if len(fam)<m.MIN:
        return out
    check(np.isfinite(data).all(),"participant completeness")
    point=effects(c,data)
    ref=m.estimate(t)["tests"]
    for k in ("prior",*m.TESTS):
        check(np.isclose(point[k],ref[k]["ab"]),"reference model")
    rng=np.random.default_rng(SEED+int(both))
    sample=resampler(g)
    cube=np.empty((draws,len(point)))
    for j in range(draws):
        i=sample(rng)
        cube[j]=list(effects(c[i],data[i]).values())
    out["stats"]=summary(point,cube)
    if both:
        out["days_after_second_draw"]=float((t.gut2_date-t.y1).dt.days.median())
    return out


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=m.OUT/"estimates.json"
    t,_,_,parts=m.locked()
    t["second"]=m.project(t,parts[6],parts[7],m.co.AWAY)
    valid=m.selected(t)
    second=valid&t.gut2_date.gt(t.y1)&t.second.notna()
    values={}
    for name,ok in (("ordered",valid),("two_stools",second)):
        v=compute(t.loc[ok],name=="two_stools")
        values[name]=v
        print("BOOT",name,v["n"],v["families"],v.get("days_after_second_draw"),DRAWS)
        for k,r in v.get("stats",{}).items():
            print(k,round(r["value"],6),np.round(r["limits"],6),r["positive"])
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),draws=DRAWS,seed=SEED,values=values))
    print("SERUM INTERVALS VERIFIED",sha(dest))


if __name__=="__main__":
    main()
