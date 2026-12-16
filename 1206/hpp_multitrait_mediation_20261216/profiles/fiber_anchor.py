"""Place a genuinely later DXA next to earlier serum and CGM in the same people.

Learn serum and glucose directions using a common subset of training families.
Do not allow a test family to enter ANY of the out-of-fold fits. Compare body
measurements and earlier assays as adjustment sets without switching samples.
Pre-stool covariates can overlap the diary. Pre-diary models are separate.
Earlier outcomes diagnose time ambiguity and cannot mediate a later sample.
    python -B profiles/fiber_anchor.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_calendar as fc
import fiber_forward as f
import numpy as np
import pandas as pd
from inventory import FAM, PID, KEY, WORK, check, sha, write, date, read, raw
from scores import apply_score, train_score, confounders
from paths import clipped, zscore, adjusted

OUT=WORK/"fiber_anchor"
TRAITS=("lipid","cgm")
BASE=("bmi","waist","hip","height")
TARGETS=("fatmass","pctfat","vat","android","trunk","ag","lean","tg","sos")
MODELS=("common","serum","size","both","extended")
CLOCKS=("stool","diary","with_cgm")


def training_score(t,ab):
    folds=t.cv_fold.to_numpy(int)
    check(t.role.eq("discovery").all() and set(folds)==set(range(5))
          and t.groupby(FAM).cv_fold.nunique().max()==1,"training folds")
    x=t.fiber.to_numpy(float)
    out=np.full(len(t),np.nan)
    for k in range(5):
        fit=folds!=k
        c=confounders(t.loc[fit],np.ones(fit.sum(),bool))
        model=train_score(ab[fit],x[fit],c)
        out[~fit]=apply_score(ab[~fit],model)
    check(np.isfinite(out).all(),"training projection")
    return out


def profiles(t,y,m):
    check(t.index.equals(y.index) and t.role.eq("discovery").all(),"training rows")
    spec={}
    active=t.device.notna().to_numpy()
    for tag in TRAITS:
        cols=[k for k in y if s.group(k)==tag]
        v=y[cols].to_numpy(float)
        idx,limits=s.scale_fit(v)
        z,cover=s.scale_apply(v[:,idx],limits)
        active &= cover>=s.MIN_FRACTION
        spec[tag]=([cols[j] for j in idx],limits,z,cover)
    take=t.loc[active]
    check(take[FAM].nunique()>=200,"common discovery panel")
    x,g=zscore(clipped(np.column_stack([take.fiber,m[active]]))).T
    c=np.column_stack([confounders(take,np.ones(len(take),bool),True),
                       take[s.FOLD].to_numpy(float),x,*[a[-1][active] for a in spec.values()]])
    return {(key,"fiber"):(names,lim,s.ridge_direction(z[active],g,c),len(take))
            for key,(names,lim,z,_) in spec.items()}


def single_draw(d):
    t=read(raw("lipid"),KEY+["collection_date"],d)
    t=t.loc[t.cohort.eq("10k")&t.research_stage.eq("00_00_visit")].copy()
    t["day"]=date(t.collection_date)
    by=t.groupby(PID,observed=True).day
    return by.min().where(by.nunique().eq(1)&by.count().eq(by.size())).reindex(d.index)


def anchors(d,tr,ev,ab):
    t=d.loc[tr]
    a=d.loc[ev].copy()
    check(not set(t[FAM])&set(a[FAM]),"participant leakage")
    y=s.training_panel(d.loc[d.role.eq("discovery")]).loc[t.index]
    spec=profiles(t,y,training_score(t,ab[tr]))
    keys=[k for names,_,_,_ in spec.values() for k in names]
    obs=s.assemble(a,keys)
    check(obs.index.equals(a.index),"panel alignment")
    for (tag,_),recipe in spec.items():
        a["score_"+tag],a["frac_"+tag]=s.score_profile(obs,recipe)
    a["serum_day"]=single_draw(a)
    return a,dict(hash=s.fingerprint(spec),training=spec[("lipid","fiber")][-1],
                  dimensions=[len(v[0]) for v in spec.values()])


def before(d,day,ref):
    cutoff=d["first"] if ref=="diary" else d.gut_date
    return day.lt(cutoff)&(d["first"]-day).dt.days.le(730)


def eligible(d,z,ref):
    ok=before(d,d.serum_day,ref)&d.score_lipid.notna()&z.later.notna()
    for k in BASE:
        ok &= before(d,d["base_"+k+"_date"],ref)&d["base_"+k].notna()
    if ref=="with_cgm":
        ok &= (before(d,d.endCGM,ref)&d.device.notna()&d.score_cgm.notna()&
               d.meanCGM.notna()&d.startCGM.le(d.endCGM))
    return ok&d[s.NUTRIENTS+s.BEHAV+s.MED].notna().all(axis=1)


def cov_blocks(t,z,ref):
    c=f.covariates(t,z)
    c=np.column_stack([c,t.frac_lipid,(t.gut_date-t.serum_day).dt.days/30])
    if ref=="with_cgm":
        c=np.column_stack([c,t.frac_cgm,pd.get_dummies(t.device,dtype=float)])
    size=zscore(clipped(t[["base_"+k for k in BASE]].to_numpy(float)))
    sex=t.sex_code.to_numpy(float)[:,None]
    size=np.column_stack([size,size*sex,size**2])
    lipid=zscore(clipped(t.score_lipid.to_numpy(float)))
    more=[k for k in s.NUTRIENTS if k!="fiber"]
    nutrients=clipped(t[more].to_numpy(float))
    extended=np.column_stack([nutrients,t[s.BEHAV+s.MED].to_numpy(float)])
    return {"common":c,"serum":np.column_stack([c,lipid]),"size":np.column_stack([c,size]),
            "both":np.column_stack([c,size,lipid]),"extended":np.column_stack([c,size,lipid,extended])}


def evaluate(d,cal,k,ref):
    z=cal[k].loc[d.index]
    valid=eligible(d,z,ref)
    t=d.loc[valid]
    w=z.loc[valid]
    g,groups=pd.factorize(t[FAM])
    out=dict(n=len(t),nf=len(groups),tests={})
    if len(groups)<f.MIN:
        return out
    cov=cov_blocks(t,w,ref)
    x,m=zscore(clipped(t[["fiber","m_fwd"]].to_numpy(float))).T
    y=f.measures(w,k)[:,0]
    tests=out["tests"]
    for name,c in cov.items():
        tests[name]=f.coefficients(c,x,m,y,g)
    for name in (["score_lipid","score_cgm","meanCGM"] if ref=="with_cgm" else ["score_lipid"]):
        v=zscore(clipped(t[name].to_numpy(float)))
        tests[name]=f.coefficients(cov["common"],x,m,v,g)
    out["lags"]=[int((t.gut_date-t.serum_day).dt.days.median()),
                 int((w.later_date-t.gut_date).dt.days.median())]
    out["before_diary"]=int((t.serum_day<t["first"]).sum())
    out["prior_dxa"]=int(cal["fatmass"].loc[t.index,"stool"].notna().sum())
    return out


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=f.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(f.__file__)),"forward version")
    d,cal,tr,ev,ab,_=f.input_data()
    a,spec=anchors(d,tr,ev,ab)
    print("RETRAIN",spec)
    data={ref:{k:evaluate(a,cal,k,ref) for k in TARGETS} for ref in CLOCKS}
    vals=[v for row in data.values() for info in row.values() for v in info["tests"].values()]
    size=len(TARGETS)*(len(CLOCKS)*(len(MODELS)+1)+2)
    for v,h in zip(vals,adjusted([v["joint"] for v in vals],size=size),strict=True):
        v["holm"]=float(h)
    print("PLANNED",size,"fit",len(vals),*MODELS,"earlier_serum earlier_cgm earlier_mean")
    for ref,panel in data.items():
        for k,item in panel.items():
            print(ref,k,item["n"]," ".join("%+.4f/%.3g"%(v["ab"],v["holm"])
                  for v in item["tests"].values()))
    OUT.mkdir(mode=0o700)
    path=OUT/"estimates.json"
    write(path,dict(code=sha(Path(__file__)),parent=sha(parent),training=spec,panels=data,
                    planned=size,estimated=len(vals)))
    print("ANCHOR VERIFIED",sha(path))


if __name__=="__main__":
    main()
