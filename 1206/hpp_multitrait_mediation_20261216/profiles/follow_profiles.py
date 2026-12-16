"""Reapply fixed discovery profiles at a dated second visit, on identical items.

Use only the two evaluation panels with the last diary day before stool.
The first measurement must precede stool. A stricter subset requires that
measurement to predate the diary. Follow-up is 90-1095 days after stool.
Blood tests use the closest valid date per assay on each side. A composite
lab panel need not correspond to a single day. All contrasts are exploratory.
    python -B profiles/follow_profiles.py
"""
import os
from pathlib import Path
import sweep as s
import attenuation as a
import time_panel as tp
import numpy as np
import pandas as pd
from inventory import WORK, KEY, PID, FAM, RAW, check, sha, write, read, date
from paths import adjusted, clipped, zscore, grouped
from phenotypes import AWAY, distinct
from scores import confounders

OUT=WORK/"follow_profiles"
GROUPS=("pressure","body","bone","anth","blood_prior")
STAGES=("past","future","forward","change")
CONDITIONS=("pre_stool","pre_diary")
TIMES=[(k,when) for k in GROUPS for when in CONDITIONS if k!="blood_prior" or when=="pre_diary"]
TESTS=len(TIMES)*len(s.X_NAMES)*len(STAGES)


def visit(d,tag,names):
    """Link each registered and instrument field to a single dated visit."""
    extra=[k.split(":",1)[1] for k in names if ":" in k]
    fixed=[k for k in names if ":" not in k]
    t=read(RAW/(s.SOURCES[tag][0]+".parquet"),[*KEY,"collection_date",*extra],d)
    t=t.loc[t.cohort.eq("10k")].copy()
    t["day"]=date(t.collection_date)
    out=[]
    clocks=[]
    for stage,prefix in [("00_00_visit","base_"),(AWAY,"wave2_")]:
        page=t.loc[t.research_stage.eq(stage)]
        g=page.groupby(PID,observed=True).day
        valid=g.nunique().eq(1)&g.size().eq(g.count())
        clock=g.min().where(valid).reindex(d.index)
        z=distinct(page,PID,extra).reindex(d.index).add_prefix(tag+":") if extra else pd.DataFrame(index=d.index)
        for k in fixed:
            val=d[prefix+k]
            keep=d[prefix+k+"_date"].eq(clock)
            if prefix=="base_":
                keep &= np.isclose(val,d[k],rtol=1.e-5)
            z[k]=val.where(keep)
        out.append(z[list(names)].astype(float).where(clock.notna(),axis=0))
        clocks.append(clock)
    return (*out,*clocks)


def blood(d,names):
    cols=[k.split(":",1)[1] for k in names]
    t=read(RAW/(s.SOURCES["blood_prior"][0]+".parquet"),[*KEY[:2],"collection_date",*cols],d)
    return lab_windows(d,t,cols)


def lab_windows(d,t,cols):
    t=t.loc[t.cohort.eq("10k")].copy()
    t["day"]=date(t.collection_date)
    z=t[cols].astype(float)
    z=z.where(np.isfinite(z)&(z>=0))
    hb="bt__hba1c_float_value"
    if hb in cols:
        z[hb]=z[hb].where(z[hb].between(3.,18.))
    # Each assay uses its nearest day. Conflicting values on that day are missing.
    v=pd.concat([t[[PID,"day"]],z],axis=1)
    pre=(v[PID].map(d["first"])-v.day).dt.days
    post=(v.day-v[PID].map(d.gut_date)).dt.days
    out=[]
    for lag,low,high in [(pre,1,365),(post,90,1095)]:
        elig=z.notna() & np.broadcast_to(lag.between(low,high).to_numpy()[:,None],z.shape)
        days=pd.DataFrame(np.broadcast_to(lag.to_numpy()[:,None],z.shape),index=z.index,columns=z.columns)
        nearest=days.where(elig).groupby(t[PID],observed=True).transform("min")
        obs=z.where(elig&days.eq(nearest))
        tab=distinct(pd.concat([t[[PID]],obs],axis=1),PID,cols).reindex(d.index)
        out.append(tab.add_prefix("blood_prior:"))
    return (*out,None,None)


def eligible(d,when,before,after):
    ok=d["last"].lt(d.gut_date)
    if before is not None:
        ok &= before.lt(d.gut_date)&(d["first"]-before).dt.days.le(730)
        ok &= (after-d.gut_date).dt.days.between(90,1095)
        if when=="pre_diary":
            ok &= before.lt(d["first"])
    else:
        check(when=="pre_diary" and after is None,"lab timing")
    return ok.to_numpy()


def project(pair,spec):
    """Both visits have exactly the same non-imputed components for each person."""
    fields,limits,b,_=spec
    check(pair[0].index.equals(pair[1].index),"paired ordering")
    p,q=[z[list(fields)].to_numpy(float) for z in pair]
    mask=np.isfinite(p)&np.isfinite(q)
    v=[]
    for data in (p,q):
        scaled,f=s.scale_apply(np.where(mask,data,np.nan),limits)
        check(np.allclose(f,mask.mean(1)),"common components")
        v.append(scaled@b)
    return np.column_stack(v),f


def model(t,values,coverage,x):
    """A pre-stool association, future level, future conditional on baseline, change."""
    g,ids=pd.factorize(t[FAM])
    if len(ids)<100:
        return None
    c=np.column_stack([confounders(t,np.ones(len(t),bool)),t.holdout,coverage])
    xx,m=zscore(clipped(t[[x,x+"_ordinary"]].to_numpy(float))).T
    u=pd.DataFrame(values,columns=["past_y","future_y"])
    y,sd=tp.clocks(u,"y")
    z=tp.fit(c,xx,m,y,g,sd)
    out={}
    a0=[]
    for tag,(b,v,p) in zip(tp.STAGES,z,strict=True):
        if tag not in STAGES:
            continue
        out[tag]=dict(a=float(b[0]),b=float(b[1]),ab=float(b[2]),p=p)
        a0.append(v)
    check(tuple(out)==STAGES,"clocks")
    inf=grouped(np.column_stack(a0),g,len(ids))*np.sqrt(len(ids)/(len(ids)-1.))
    return dict(n=len(t),families=len(ids),roles=[int(t.role.eq(r).sum()) for r in s.EVAL],
                corr=float(y[:,0]@y[:,1]/(len(y)-1)),estimates=out),inf,ids


def run(d,weights,observed,reps=19999):
    check(d.role.isin(s.EVAL).all() and d.groupby(FAM).role.nunique().max()==1,"family split")
    valid=s.common_rows(d)
    families=pd.Index(d[FAM].unique())
    data={}
    estimates=[]
    deriv=[]
    for tag,when in TIMES:
        past,future,before,after=observed[tag]
        check(d.index.equals(past.index),"phenotype order")
        ok=valid&eligible(d,when,before,after)
        for x in s.X_NAMES:
            values,f=project((past,future),weights[tag,x])
            take=ok&(f>=s.MIN_FRACTION)
            label="/".join((tag,when,x))
            result=model(d.loc[take],values[take],f[take],x)
            if result is None:
                data[label]=dict(available=False,n=int(take.sum()))
                continue
            entry,u,ids=result
            entry.update(available=True,mean_fraction=float(f[take].mean()))
            data[label]=entry
            estimates.extend(entry["estimates"].values())
            ix=families.get_indexer(ids)
            check(ix.min()>=0,"unmatched family")
            q=np.zeros((len(families),len(STAGES)))
            q[ix]=u
            deriv.append(q)
    check(len(data)*len(STAGES)==TESTS,"test family")
    sig,crit=a.intervals(np.column_stack(deriv),112829,reps=reps,quantile=.95)
    h=adjusted([v["p"] for v in estimates],size=TESTS)
    for r,sd,p in zip(estimates,sig,h,strict=True):
        r.update(holm=float(p),interval=[float(r["ab"]+u*sd) for u in (-1.96,1.96)],
                 simultaneous=[float(r["ab"]+u*sd) for u in (-crit,crit)])
    return dict(tests=TESTS,estimated=len(h),critical=crit,results=data)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=s.SAVETO/"checks.json"
    info=s.get(parent)
    check(info["code"]==s.check_dirs(),"source sweep")
    raw=s.joined()
    tr=raw.loc[raw.role.eq("discovery")]
    weights=s.learn(tr,s.training_panel(tr))
    check(s.fingerprint(weights)==info["recipe"],"discovery profiles")
    d,_,_=s.evaluation_scores(raw)
    obs={}
    for tag in GROUPS:
        names=weights[tag,"upf"][0]
        check(all(names==weights[tag,x][0] for x in s.X_NAMES),"common panel")
        obs[tag]=blood(d,names) if tag=="blood_prior" else visit(d,tag,names)
        print("VISITS",tag,len(names),flush=True)
    result=run(d,weights,obs)
    print("TIMED PROFILES",result["estimated"],"of",TESTS,result["critical"])
    for key,v in result["results"].items():
        if not v["available"]:
            print(key,"insufficient")
            continue
        print("%-32s %4d r%+.3f"%(key,v["n"],v["corr"]),
              " ".join("%+.4f H%.4g"%(p["ab"],p["holm"]) for p in v["estimates"].values()))
    OUT.mkdir(mode=0o700)
    path=OUT/"estimates.json"
    write(path,dict(code=sha(Path(__file__)),parent=sha(parent),stages=STAGES,**result))
    print("FOLLOW PROFILES VERIFIED",sha(path))


if __name__=="__main__":
    main()
