"""Stress prior-serum persistence and measurement error in the strict sequence.

Let L be the first serum score and U the earlier stool score. The linear
stool shift is A*(b1-k*b0), where A relates diet to U, b0 and b1 relate U
to L and Y given diet, and k is the conditional coefficient of L in the
last equation. The endpoints k=0 and k=1 reproduce the later-level and
paired-difference estimands. Intermediate k values have different targets.

A second exercise supposes that the clipped L has independent additive
error. R is reliability of L residual to covariates, diet and U. Then
the corrected k equals fitted k/R. R must exceed the squared partial
correlation of L and Y. R is hypothetical, not an assay estimate. In
particular, a two-year retest correlation is not a reliability estimate.
Bootstrap ranges over test families use frozen discovery projections.
    python -B profiles/serum_persistence.py
"""
import os
from pathlib import Path
import sweep as s
import serum_order_refit as refit
import serum_intervention as iv
import serum_intervals as b
import serum_forward as m
import numpy as np
import pandas as pd
from inventory import FAM, WORK, sha, write, check
from paths import clipped, zscore

OUT=WORK/"serum_persistence"
DRAWS=4999
SEED=960017
REL=(100,90,80,70,60,50)
CARRY=(0,25,50,75,100)


def residual_paths(r):
    """Input columns are X, U, L, Y after adjustment for covariates."""
    x,u,l,y=r.T
    a=x@u/(x@x)
    w=u-x*a
    b0=w@l/(w@w)
    b1=w@y/(w@w)
    h=l-x*(x@l/(x@x))-w*b0
    t=y-x*(x@y/(x@x))-w*b1
    k=(h@t)/(h@h)
    p=(h@t)**2/((h@h)*(t@t))
    out=dict(follow=a*b1,prior=a*b0,change=a*(b1-b0),
             stool_combined=a*(b1-k*b0),persistence=k,partial_r2=p)
    for v in CARRY:
        out["carry_"+str(v)]=a*(b1-(v/100.)*b0)
    return out


def calculate(c,data):
    x,u=zscore(clipped(data[:,:2])).T
    l,y=m.scaled(data[:,2:]).T
    r=b.residual(c,np.column_stack([x,u,l,y]))
    return residual_paths(r)


def corrected(row,reliability):
    check(0<reliability<=1,"conditional reliability")
    if row["partial_r2"]>=reliability:
        return None
    return row["follow"]-row["prior"]*row["persistence"]/reliability


def zero_point(row):
    if abs(row["follow"])<=1.e-12:
        return None
    root=row["prior"]*row["persistence"]/row["follow"]
    if not row["partial_r2"]<root<=1.:
        return None
    return float(root)


def study(c,data,g,draws=DRAWS):
    rng=np.random.default_rng(SEED)
    sample=b.resampler(g)
    point=calculate(c,data)
    cube=np.empty((draws,len(point)))
    vals={v:[] for v in REL}
    for n in range(draws):
        i=sample(rng)
        row=calculate(c[i],data[i])
        cube[n]=list(row.values())
        for v,z in vals.items():
            u=corrected(row,v/100.)
            if u is not None:
                z.append(u)
    out=b.summary(point,cube)
    table={}
    for v,z in vals.items():
        table[str(v)]=dict(value=corrected(point,v/100.),valid=len(z),
                           limits=np.quantile(z,[.025,.5,.975]).tolist() if len(z)>=30 else None)
    return dict(stats=out,root=zero_point(point),reliability=table)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=iv.OUT/"estimates.json"
    other=refit.OUT/"estimates.json"
    old,prior=s.get(parent),s.get(other)
    check(old["code"]==sha(Path(iv.__file__)) and prior["code"]==sha(Path(refit.__file__)),
          "strict references")
    t=m.locked()[0]
    v=iv.a.enrich(t.loc[iv.strict(t)]).dropna(subset=iv.a.SIZE)
    g,f=pd.factorize(v[FAM])
    check(len(v)==prior["n"] and len(f)==prior["nf"],"strict sample")
    data=v[["x_predicted","micro","serum0","serum1"]].to_numpy(float)
    rows={}
    print("STRICT",len(v),len(f))
    for key in ("scheduled","size"):
        row=study(iv.design(v,key),data,g)
        rows[key]=row
        print("MODEL",key,"ZERO",row["root"])
        for label,r in row["stats"].items():
            if label in ("persistence","stool_combined"):
                name="prior_persistence" if label=="persistence" else label
                check(np.isclose(r["value"],old["models"][key]["stats"][name]["value"]),"intervention")
            if label in ("follow","prior","stool_combined","change"):
                value=prior["stats"][key+".plant."+label]["value"]
                check(np.isclose(r["value"],value),"retrained point")
            print(label,round(r["value"],6),np.round(r["limits"],6))
        for label,r in row["reliability"].items():
            print("R",label,r["value"],r["valid"],np.round(r["limits"],6) if r["limits"] else None)
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),refit=sha(other),
                    rows=rows,n=len(v),nf=len(f),draws=DRAWS,seed=SEED))
    print("SERUM PERSISTENCE VERIFIED",sha(dest))


if __name__=="__main__":
    main()
