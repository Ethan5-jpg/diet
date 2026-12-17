"""Estimate the level and change paths in a comparable follow-up population.

Keep the same calendar-supported comparison group as serum_selection. Fit
logistic models of return using only earlier data. Overlap weights are the
probability of the opposite response status (Li, Morgan & Zaslavsky, 2018).
A small fixed ridge penalty on the sum loss stabilizes near-separation.
Print realized balance and weight concentration. Do not substitute data
from comparison subjects for missing outcomes. The estimand is restricted
to overlap and does not recover a full-cohort or randomized effect.
    python -B profiles/serum_overlap.py
"""
import os
from pathlib import Path
import sweep as s
import serum_selection as sel
import serum_intervention as iv
import serum_forward as m
import serum_intervals as b
import numpy as np
import pandas as pd
from scipy.special import expit
from inventory import FAM, WORK, check, sha, write
from paths import clipped, zscore

OUT=WORK/"serum_overlap"
SEED=102881
DRAWS=1999
PENALTY=.25
COLUMNS=("age","sex","year","cos","sin","question_gap","stool_gap",
         *iv.a.SIZE,"smoke","no_alcohol","frequent",*iv.a.RISK,"food","gut","serum")


def overlap(z,v,penalty=PENALTY):
    n,k=len(z),len(v)
    check(n>0 and k>0 and penalty>0,"positive inputs")
    x=np.column_stack([np.ones(n+k),np.vstack([z,v])])
    y=np.arange(n+k)<n
    coef=np.zeros(x.shape[1])
    coef[0]=np.log(n/k)
    reg=np.eye(x.shape[1])*penalty
    reg[0,0]=0.
    def loss(w):
        h=x@w
        return np.logaddexp(0.,np.where(y,-h,h)).sum()+.5*w@reg@w
    for _ in range(60):
        eta=x@coef
        p=expit(eta)
        grad=x.T@(p-y)+reg@coef
        if np.linalg.norm(grad)<1.e-6:
            a,d=expit(-eta[:n]),p[n:]
            check(abs(a.sum()-d.sum())<2.e-6 and a.sum()>1.e-6,"overlap mass")
            return a/a.sum(),d/d.sum(),a.mean()
        curvature=p*(1.-p)
        step=np.linalg.solve((x.T*curvature)@x+reg,grad)
        initial=loss(coef)
        for j in range(30):
            move=step/(2**j)
            if loss(coef-move)<=initial-.1*grad@move+1.e-10:
                coef-=move
                break
    raise ValueError("overlap convergence")


def evaluate(c,data,z,v,ends):
    out={}
    for key,n in zip(sel.SPEC[1:],ends[1:],strict=True):
        w,a,mass=overlap(z[:,:n],v[:,:n])
        gap=np.abs(w@z-a@v)
        row=sel.stats(c,data,w)
        row.update(ess=1./(w@w),compare_ess=1./(a@a),max_weight=w.max()*len(w),
                   mass=mass,max_gap=gap.max(),mean_gap=gap.mean(),max_used=gap[:n].max())
        out.update({key+"."+k:u for k,u in row.items()})
    return out


def boot(c,data,z,v,ends,g,gv,draws=DRAWS):
    point=evaluate(c,data,z,v,ends)
    rng=np.random.default_rng(SEED)
    left=b.resampler(g)
    right=b.resampler(gv)
    cube=np.empty((draws,len(point)))
    for j in range(draws):
        i=left(rng)
        row=evaluate(c[i],data[i],z[i],v[right(rng)],ends)
        cube[j]=list(row.values())
        if (j+1)%500==0:
            print("FIT",j+1)
    return b.summary(point,cube)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=sel.OUT/"estimates.json"
    old=s.get(parent)
    check(old["code"]==sha(Path(sel.__file__)),"comparison definition")
    t,_,_,parts=m.locked()
    t=iv.a.enrich(t.loc[iv.strict(t)]).dropna(subset=iv.a.SIZE)
    v,n=sel.comparison(t,parts)
    g,f=pd.factorize(t[FAM])
    gv,fv=pd.factorize(v[FAM])
    size=[len(t),len(f),n,len(v),len(fv)]
    check(old["size"]==size,"comparison cohorts")
    z,a,ends=sel.features(t,v)
    w,u,mass=overlap(z,a)
    gap=z.mean(0)-a.mean(0)
    check(np.isclose(old["rows"]["unweighted.max_gap"]["value"],abs(gap).max()),"initial balance")
    fields=dict(zip(COLUMNS,np.column_stack([gap,w@z-u@a]).tolist(),strict=True))
    print("COHORT",size)
    for name,val in fields.items():
        if abs(val[0])>=.25:
            print("DIFFERENCE",name,np.round(val,6))
    c=iv.design(t,"scheduled")
    data=np.column_stack([zscore(clipped(t[["x_predicted","micro"]].to_numpy(float))),
                          m.scaled(t[["serum0","serum1"]].to_numpy(float))])
    rows=boot(c,data,z,a,ends,g,gv)
    for k,r in rows.items():
        print(k,round(r["value"],6),np.round(r["limits"],6))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),size=size,fields=fields,
                    rows=rows,draws=DRAWS,seed=SEED,penalty=PENALTY))
    print("SERUM OVERLAP VERIFIED",sha(dest))


if __name__=="__main__":
    main()
