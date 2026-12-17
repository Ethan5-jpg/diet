"""Stress sensitivity to selection into the repeat serum panel.

Match returning participants to an earlier-assay comparison set without
later lipidomics. Exclude discovery and returning families and restrict the
comparison to the observed range of first stool dates in the ordered panel.
Tilt returning participants toward the comparison means using regularized
exponential weights. Include early measurements only. Recompute weights
in a two-sample family bootstrap, holding variable scales and clipping
thresholds fixed. This addresses observed imbalances on the common calendar
window only. It cannot diagnose unobserved selection.
    python -B profiles/serum_selection.py
"""
import os
from pathlib import Path
import sweep as s
import serum_diaries as diary
import serum_forward as m
import serum_intervention as iv
import serum_extension as ext
import serum_intervals as b
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from paths import clipped, zscore

OUT=WORK/"serum_selection"
DRAWS=2999
SEED=100216
PENALTY=.05
SPEC=("unweighted","demographic","clinical","scores")


def comparison(t,parts):
    d,_,tr,_,recipes,family,taxa,gut,spec,fit=parts
    v,f=ext.population()
    check(f.reindex(v.index).equals(family.reindex(v.index)),"family sources")
    blocked=pd.concat([family.loc[d.index[tr|fit]],family.loc[m.co.serum_dates().index]])
    v=v.loc[~v[FAM].isin(blocked)].copy()
    check(not set(v[FAM])&set(t[FAM]),"disjoint comparison")
    v["y0"]=m.a.single_draw(v)
    v=v.loc[v.question.lt(v.y0)&v.y0.lt(v.gut_date)].copy()
    v["serum0"]=diary.baseline(v,spec[("lipid","fiber")])
    v=v.loc[v.serum0.notna()].copy()
    v=iv.a.enrich(v).dropna(subset=iv.a.SIZE)
    size=len(v)
    v=v.loc[v.gut_date.between(t.gut_date.min(),t.gut_date.max())].copy()
    check(v[FAM].nunique()>=m.MIN,"common calendar support")
    v["micro"]=m.project(v,taxa,gut)
    v["x_predicted"]=m.e.predict(v,recipes["predicted"])
    return v,size


def features(t,v):
    a=pd.concat([t,v],axis=0,verify_integrity=True)
    year=(a.gut_date-pd.Timestamp("2019-01-01")).dt.days.to_numpy(float)/365.25
    common=np.column_stack([a.age_calendar_years,a.sex_code,year,
                            np.cos(2*np.pi*year),np.sin(2*np.pi*year),
                            (a.y0-a.question).dt.days,(a.gut_date-a.y0).dt.days]).astype(float)
    history=np.column_stack([a[iv.a.SIZE].to_numpy(float),iv.a.habits(a)])
    scores=a[["x_predicted","micro","serum0"]].to_numpy(float)
    x=np.column_stack([clipped(common),clipped(history[:,:3]),history[:,3:],clipped(scores)])
    sd=x.std(0,ddof=1)
    check(np.isfinite(x).all(),"balancing features")
    z=(x-x.mean(0))/np.where(sd<1.e-10,1.,sd)
    ends=(0,common.shape[1],x.shape[1]-3,x.shape[1])
    return z[:len(t)],z[len(t):],ends


def tilt(x,target,penalty=PENALTY):
    if not x.shape[1]:
        return np.ones(len(x))/len(x)
    check(x.shape[1]==len(target) and penalty>0,"calibration design")
    h=x-target
    eye=np.eye(h.shape[1])*penalty
    def evaluate(k):
        t=h@k
        val=np.exp(t-t.max())
        loss=t.max()+np.log(val.sum())+.5*penalty*(k@k)
        return loss,val/val.sum()
    k=np.zeros(h.shape[1])
    for _ in range(50):
        loss,w=evaluate(k)
        mu=w@h
        grad=mu+penalty*k
        if np.linalg.norm(grad)<1.e-7:
            return w
        step=np.linalg.solve(h.T@(h*w[:,None])-np.outer(mu,mu)+eye,grad)
        for j in range(30):
            move=step/(2**j)
            if evaluate(k-move)[0]<=loss-.1*grad@move+1.e-13:
                k-=move
                break
    raise ValueError("weighting convergence")


def stats(c,data,w):
    d=np.sqrt(w)[:,None]
    x,u,l,y=b.residual(c*d,data*d).T
    a,beta,ab,_=b.path(x,u,np.column_stack([l,y]))
    r=b.residual(np.column_stack([c,data[:,2]])*d,data[:,[0,1,3]]*d)
    a0,b0,cond,_=b.path(*r.T)
    return dict(follow=ab[1],prior=ab[0],change=ab[1]-ab[0],outcome=a*b0,both=cond)


def calc(c,data,z,target,ends):
    out={}
    for name,n in zip(SPEC,ends,strict=True):
        w=tilt(z[:,:n],target[:n])
        diff=np.abs(w@z-target)
        values=stats(c,data,w)
        values.update(ess=1./(w@w),max_weight=len(w)*w.max(),
                      max_gap=diff.max(),mean_gap=diff.mean(),max_score=diff[-3:].max())
        out.update({name+"."+k:v for k,v in values.items()})
    return out


def run(c,data,z,compare,ends,g,gv,draws=DRAWS):
    rng=np.random.default_rng(SEED)
    sample=b.resampler(g)
    target=b.resampler(gv)
    point=calc(c,data,z,compare.mean(0),ends)
    mat=np.empty((draws,len(point)))
    for j in range(draws):
        i=sample(rng)
        mean=compare[target(rng)].mean(0)
        mat[j]=list(calc(c[i],data[i],z[i],mean,ends).values())
    return b.summary(point,mat)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=iv.OUT/"estimates.json"
    ref=s.get(parent)
    check(ref["code"]==sha(Path(iv.__file__)),"strict cohort")
    panel,_,_,parts=m.locked()
    t=iv.a.enrich(panel.loc[iv.strict(panel)]).dropna(subset=iv.a.SIZE)
    v,n=comparison(t,parts)
    g,f=pd.factorize(t[FAM])
    gv,fv=pd.factorize(v[FAM])
    print("TARGET",len(t),len(f),n,len(v),len(fv))
    z,zv,ends=features(t,v)
    c=iv.design(t,"scheduled")
    data=np.column_stack([zscore(clipped(t[["x_predicted","micro"]].to_numpy(float))),
                          m.scaled(t[["serum0","serum1"]].to_numpy(float))])
    rows=run(c,data,z,zv,ends,g,gv)
    old=ref["models"]["scheduled"]
    check(len(t)==old["n"] and
          np.isclose(rows["unweighted.outcome"]["value"],old["stats"]["stool_combined"]["value"]),
          "ordered path replay")
    for k,r in rows.items():
        print(k,round(r["value"],6),np.round(r["limits"],6))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),population=sha(Path(ext.__file__)),
                    baseline=sha(Path(diary.__file__)),size=[len(t),len(f),n,len(v),len(fv)],
                    seed=SEED,draws=DRAWS,penalty=PENALTY,rows=rows))
    print("SERUM SELECTION VERIFIED",sha(dest))


if __name__=="__main__":
    main()
