"""Propagate uncertainty in an NMR surrogate for the serum pattern.

Estimate concordance of path directions in two distinct follow-up family
sets. Assess the measured profile and NMR analogue separately. Both use the
same training exclusions. Compare the unrestricted follow-up path with the
path on a strict subset having a molecular lipid panel between the survey
and the stool. Only in this subset adjust the outcome equation and then
both equations for the intervening molecular score. Never subtract scores
from different assays. Refit NMR calibration on resampled training families
and resample both evaluation sets independently. Other training steps stay
frozen. Simultaneous positivity is descriptive, not a significance test.
    python -B profiles/serum_transport.py
"""
from pathlib import Path
import os
import sweep as s
import serum_clinical as h
import serum_orthogonal_assay as nm
import serum_forward as m
import serum_intervals as b
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from paths import clipped, zscore

OUT=WORK/"serum_transport"
DRAWS=2999
SEED=993595
NAMES=("measured","nmr")
SPECS=("basic","clinical")
TARGETS=("all","strict","outcome","both")


def sample(t,day,old,first):
    check(t.question.lt(t.gut_date).all() and day.gt(t.gut_date).all(),"time order")
    c=m.covariates(t.assign(y1=day))
    designs=[c,np.column_stack([c,h.models(t)[2][1]])]
    diet=t[["x_predicted","micro"]].to_numpy(float)
    ok=t.question.lt(first)&first.lt(t.gut_date)&old.notna()
    g,fam=pd.factorize(t[FAM])
    check(g.min()==0 and t.loc[ok,FAM].nunique()>=m.MIN,"ordered panel")
    out=dict(n=len(g),nf=len(fam),strict=int(ok.sum()),strict_families=int(t.loc[ok,FAM].nunique()),
             days=float((day-t.gut_date).dt.days.median()))
    return (g,designs,diet,old.where(ok).to_numpy(float)),out


def prepare():
    t,cal,info=h.prepare()
    rule,cols,apply,train=nm.training(info)
    z=cal["nmr_total_tg"]
    first=m.a.single_draw(t)
    old=nm.diary.baseline(t,rule)
    rows,_=nm.samples(t,z.later_date,cols)
    x,valid=apply(rows)
    reserved=t[FAM].isin(info[-1].loc[m.co.serum_dates().index])
    complete=t[h.a.SIZE].notna().all(axis=1)
    sel=(~reserved)&valid&z.later_date.notna()&complete
    assay=cal["serum"]
    keep=assay.later.notna()&complete
    check(not set(t.loc[keep,FAM])&set(t.loc[sel,FAM]),"distinct follow-up families")
    one,ma=sample(t.loc[keep],assay.later_date[keep],assay.stool[keep],assay.stool_date[keep])
    two,mb=sample(t.loc[sel],z.later_date[sel],old[sel],first[sel])
    meta=dict(measured=ma,nmr=mb,calibration=len(train[1]),nf=int(train[2].max()+1))
    return train,(one,two),assay.later[keep].to_numpy(float),x[sel],meta


def estimate(c,z,l,y):
    x,u,f=zscore(clipped(np.column_stack([z,y]))).T
    r=b.residual(c,np.column_stack([x,u,f]))
    a,b1,ab,total=b.path(*r.T)
    keep=np.isfinite(l)
    raw=np.column_stack([z[keep],y[keep],l[keep]])
    x,u,f,early=zscore(clipped(raw)).T
    r=b.residual(c[keep],np.column_stack([x,u,f]))
    a0,_,paired,_=b.path(*r.T)
    q=b.residual(np.column_stack([c[keep],early]),np.column_stack([x,u,f]))
    _,bm,cond,_=b.path(*q.T)
    return dict(all=ab,strict=paired,outcome=a0*bm,both=cond,a=a,b=b1,total=total)


def calc(train,panels,y,w,idx):
    fit,ix,iy=idx
    beta,center=nm.n.model(train[0][fit],train[1][fit])
    predicted=w@beta+center
    out={}
    for name,data,future,i in zip(NAMES,panels,(y,predicted),(ix,iy),strict=True):
        _,designs,z,prior=data
        for spec,c in zip(SPECS,designs,strict=True):
            row=estimate(c[i],z[i],prior[i],future[i])
            out.update({name+"."+spec+"."+k:v for k,v in row.items()})
    return out


def run(train,panels,y,w,draws=DRAWS):
    groups=[train[2],panels[0][0],panels[1][0]]
    point=calc(train,panels,y,w,[np.arange(len(g)) for g in groups])
    samplers=[b.resampler(g) for g in groups]
    rng=np.random.default_rng(SEED)
    cube=np.empty((draws,len(point)))
    for j in range(draws):
        idx=[sample_(rng) for sample_ in samplers]
        row=calc(train,panels,y,w,idx)
        cube[j]=list(row.values())
        if (j+1)%500==0:
            print("DRAW",j+1)
    stats=b.summary(point,cube)
    agreement={}
    for spec in SPECS:
        for term in TARGETS:
            field=spec+"."+term
            i,j=[list(point).index(k+"."+field) for k in NAMES]
            agreement[field]=int(((cube[:,i]>0)&(cube[:,j]>0)).sum())
    return stats,agreement


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=nm.OUT/"estimates.json"
    other=h.OUT/"estimates.json"
    cross,clinical=s.get(parent),s.get(other)
    check(cross["code"]==sha(Path(nm.__file__)) and clinical["code"]==sha(Path(h.__file__)),
          "assay and history versions")
    train,panels,y,w,meta=prepare()
    print("PANELS",meta)
    check(meta["measured"]["n"]==clinical["rows"]["serum"]["all"]["n"] and
          meta["nmr"]["n"]==cross["rows"]["panel.basic"]["counts"][0] and
          meta["calibration"]==cross["meta"]["train"],"cohorts")
    stats,agreement=run(train,panels,y,w)
    for spec,key in zip(SPECS,("plant","size"),strict=True):
        m0=clinical["rows"]["serum"]["all"]["models"][key]["follow"]["ab"]
        m1=cross["rows"]["panel."+spec]["tests"]["follow"]["ab"]
        for name,old in zip(NAMES,[m0,m1],strict=True):
            check(np.isclose(stats[name+"."+spec+".all"]["value"],old),"held-out path")
    for k,r in stats.items():
        if k.split(".")[-1] in TARGETS:
            print(k,round(r["value"],6),np.round(r["limits"],6),r["positive"])
    print("BOTH",agreement)
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),clinical=sha(other),
                    intervals=sha(Path(b.__file__)),meta=meta,stats=stats,
                    concordance=agreement,seed=SEED,draws=DRAWS))
    print("SERUM TRANSPORT VERIFIED",sha(dest))


if __name__=="__main__":
    main()
