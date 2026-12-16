"""Account for the first measured serum panel between diet report and stool.

Compare X = -0.5 and +0.5 SD in strict question -> first serum -> stool ->
second serum order. Standardize the fitted outcome over the first serum
under X and an independent draw from the marginal stool distribution under
X' given covariates. Integrate linear and cross-product terms analytically.
The intervention analogue follows VanderWeele, Vansteelandt & Robins
(2014), PMCID PMC4214081. The contrast is model based. Causal interpretation
requires exchangeability, positivity, consistency and appropriate models.
A questionnaire score does not specify a dietary intervention.
    python -B profiles/serum_intervention.py
"""
import os
from pathlib import Path
import sweep as s
import serum_forward as m
import serum_intervals as b
import serum_sensitivity as a
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, write, sha
from paths import clipped, zscore

OUT=WORK/"serum_intervention"
DRAWS=4999
SEED=818641
LEVELS=(-.5,.5)


def fit(c,*terms,y):
    d=np.column_stack([c,*terms])
    return np.linalg.lstsq(d,y,rcond=1.e-10)[0]


def paths(c,x,l,u,y):
    al=fit(c,x,y=l)[-1]
    am,lm=fit(c,x,l,y=u)[-2:]
    direct,by,bm=fit(c,x,l,u,y=y)[-3:]
    total=fit(c,x,y=y)[-1]
    first=al*by
    stool=am*bm
    both=al*lm*bm
    check(np.isclose(total,direct+first+stool+both),"recursive decomposition")
    beta0=fit(c,x,u,y=l)[-1]
    beta1=fit(c,x,u,y=y)[-1]
    check(np.isclose(beta1,bm+by*beta0),"prior slope")
    return dict(total=total,direct=direct,prior_alone=first,stool_alone=stool,
                sequential=both,stool_combined=stool+both,prior_persistence=by,
                prior_b=beta0,later_b=beta1,adjusted_b=bm)


def randomized(c,x,l,u,y,interactions):
    # With independent draws, E(L*M|C)=E(L|C)*E(M|C). No assumption of
    # independence between these variables in the observed cohort.
    lfit=fit(c,x,y=l)
    ufit=fit(c,x,y=u)
    def terms(v,w,z):
        basic=[v,w,z]
        return basic+[v*w,v*z,w*z] if interactions else basic
    coef=fit(c,*terms(x,l,u),y=y)
    def mean(h,k):
        v=np.full(len(c),h)
        w=c@lfit[:-1]+lfit[-1]*h
        z=c@ufit[:-1]+ufit[-1]*k
        return np.mean(np.column_stack([c,*terms(v,w,z)])@coef)
    lo,hi=LEVELS
    hh,hl,lh,ll=mean(hi,hi),mean(hi,lo),mean(lo,hi),mean(lo,lo)
    return dict(indirect_high=hh-hl,indirect_low=lh-ll,
                other_high=hl-ll,other_low=hh-lh,randomized_total=hh-ll)


def calculations(c,v):
    x,u=zscore(clipped(v[:,:2])).T
    l,y=m.scaled(v[:,2:]).T
    out=paths(c,x,l,u,y)
    alt=randomized(c,x,l,u,y,True)
    out.update({"interaction_"+k:w for k,w in alt.items()})
    return out


def design(v,key):
    if key=="scheduled":
        return m.covariates(v)
    age=(v.age_calendar_years.to_numpy(float)-50.)/10.
    sex=v.sex_code.to_numpy(float)
    year=(v.question-pd.Timestamp("2019-01-01")).dt.days.to_numpy(float)/365.25
    basic=np.column_stack([np.ones(len(v)),age,sex,age*sex,age**2,year,
                           np.cos(2*np.pi*year),np.sin(2*np.pi*year)])
    if key=="survey":
        return basic
    more=np.column_stack([basic,a.habits(v)])
    if key=="history":
        return more
    check(key=="size","covariates")
    return np.column_stack([more,clipped(v[a.SIZE].to_numpy(float))])


def strict(t):
    return m.selected(t)&t.question.lt(t.y0)


def evaluate(t,key,draws=DRAWS):
    check(strict(t).all(),"strict order")
    c=design(t,key)
    v=t[["x_predicted","micro","serum0","serum1"]].to_numpy(float)
    g,fam=pd.factorize(t[FAM])
    point=calculations(c,v)
    x,u=zscore(clipped(v[:,:2])).T
    l,y=m.scaled(v[:,2:]).T
    r=randomized(c,x,l,u,y,False)
    check(np.isclose(r["indirect_high"],point["stool_combined"])
          and np.isclose(r["randomized_total"],point["total"]),"linear intervention")
    rng=np.random.default_rng(SEED)
    sample=b.resampler(g)
    mat=np.empty((draws,len(point)))
    for i in range(draws):
        ix=sample(rng)
        mat[i]=list(calculations(c[ix],v[ix]).values())
    out=b.summary(point,mat)
    return dict(n=len(t),nf=len(fam),stats=out,below=int((x<LEVELS[0]).sum()),
                above=int((x>LEVELS[1]).sum()))


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=a.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(a.__file__)),"clinical adjustments")
    t=m.locked()[0]
    v=a.enrich(t.loc[strict(t)]).dropna(subset=a.SIZE)
    models={}
    for k in ("scheduled","survey","history","size"):
        row=evaluate(v,k)
        models[k]=row
        print("ORDER",k,row["n"],row["nf"],row["below"],row["above"])
        for label,r in row["stats"].items():
            if label in ("total","direct","prior_alone","stool_alone","sequential",
                         "stool_combined","interaction_indirect_high","interaction_indirect_low"):
                print(label,round(r["value"],6),np.round(r["limits"],6),r["positive"])
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),models=models,
                    levels=LEVELS,seed=SEED,draws=DRAWS))
    print("SERUM INTERVENTION VERIFIED",sha(dest))


if __name__=="__main__":
    main()
