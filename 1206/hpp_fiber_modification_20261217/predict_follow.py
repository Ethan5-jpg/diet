"""Compare score, Shannon, historical three-taxon, PC and combined changes in R2.

Use raw untrimmed, fixed endpoints (log fat/lean for DXA, arithmetic mean
for CGM, calibrated serum profile in laboratory direction units). Keep
time, host and device variables common. No clipping of evaluation labels.
The 170-person subset reuses some of the larger paired cohort.
"""
import study_io as io
import panels as pa
import locked_cv as cv
import numpy as np
import pandas as pd
from inventory import FAM, check


def outcomes(later,prior=None,extra=None):
    out={"follow":(later,np.empty((len(later),0)))}
    if prior is not None:
        out["change"]=(later-prior,np.empty((len(later),0)))
        out["conditioned"]=(later,prior[:,None] if extra is None else extra)
    return out


def serum():
    a,t,_,ab=pa.serum()
    host=np.c_[t.age_calendar_years,t.sex_code,t.bmi,t.waist,t.height,
               pa.risk.habits(t),pa.sf.covariates(t)[:,5:]]
    return cv.Data("serum",a.groups,host,a.raw,ab,outcomes(t.serum1.to_numpy(float),
                                                         t.serum0.to_numpy(float)))


def host(t,z,ref):
    h=np.column_stack([t.age_calendar_years,t.sex_code,t.base_bmi,t.base_height,t.base_hip,
                       t.base_waist,pa.f.covariates(t,z,ref),t[pa.p.NUT+io.s.MED+io.s.BEHAV]])
    return h.astype(float)


def dxa(d,cal,ab,ref):
    t=d.loc[pa.p.support(d,cal,ref)]
    z=cal["fatmass"].loc[t.index]
    def tissue(day):
        return np.log(np.column_stack([cal[k].loc[t.index,day].to_numpy(float)
                                       for k in ("fatmass","lean")]))
    later=tissue("later")
    past=tissue(ref) if ref else None
    out=outcomes(later[:,0]-later[:,1],past[:,0]-past[:,1] if ref else None,past)
    raw=t[["fiber","m_fwd","gut_shannon","panel3"]].to_numpy(float)
    return cv.Data("dxa_"+(ref or "later"),pd.factorize(t[FAM])[0],host(t,z,ref),raw,
                   ab[d.index.get_indexer(t.index)],out,t.days.to_numpy(float))


def glucose(d,cal,ab,ref):
    z=cal["meanCGM"]
    sel=z.later.notna()&d.m_fwd.notna()&d[io.s.NUTRIENTS+io.s.BEHAV+io.s.MED].notna().all(axis=1)
    if ref:
        sel &= z[ref].notna()
    for k in pa.p.BASE:
        sel &= pa.p.anchor.before(d,d["base_"+k+"_date"],"stool")&d["base_"+k].gt(0)
    t=d.loc[sel]
    z=z.loc[sel]
    if t[FAM].nunique()<80:
        return None
    check(t.gut_date.lt(z.later_date).all(),"CGM calendar")
    h=host(t,z,ref)
    for k in (("later",ref) if ref else ("later",)):
        h=np.column_stack([h,pd.get_dummies(z[k+"_device"],dtype=float)])
    raw=t[["fiber","m_fwd","gut_shannon","panel3"]].to_numpy(float)
    out=outcomes(z.later.to_numpy(float),z[ref].to_numpy(float) if ref else None)
    return cv.Data("cgm_"+(ref or "later"),pd.factorize(t[FAM])[0],h,raw,ab[sel],out,
                   t.days.to_numpy(float))


def series():
    yield serum()
    d,cal,_,_,ab,_=pa.f.input_data()
    for ref in ("","stool","diary"):
        yield dxa(d,cal,ab,ref)
    for ref in ("","stool"):
        item=glucose(d,cal,ab,ref)
        if item is not None:
            yield item


def main():
    io.preflight()
    io.result("primary")
    out={}
    print("PP",cv.MODELS,flush=True)
    for a in series():
        print("START",a.label,len(a.g),flush=True)
        out[a.label]=page=cv.evaluate(a)
        for k,v in page.items():
            print(a.label,k,v["n"],v["nf"],round(v["base_r2"],5),
                  *[round(v["rows"][name]["pp"],4) for name in cv.MODELS],flush=True)
    io.save(__file__,dict(seeds=cv.SEEDS,folds=cv.FOLDS,draws=cv.DRAWS,results=out),
            ["panels.py","locked_cv.py"],["primary"])


if __name__=="__main__":
    main()
