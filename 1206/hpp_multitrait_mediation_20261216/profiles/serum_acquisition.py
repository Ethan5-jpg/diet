"""Examine recorded time of blood draw and ultrasound quality on dated pairs.

Use local clock times only when recorded, without inferring fasting status.
For ultrasound rebuild the three replicate readings, and adjust for scan
geometry, stability and acquisition date in addition to body and risk factors.
The noise subtraction assumes independent replicate errors within a visit.
    python -B profiles/serum_acquisition.py
"""
from pathlib import Path
import os
import sweep as s
import serum_extension as ext
import serum_forward as m
import serum_sensitivity as a
import fiber_echo as echo
import liver_check as lc
import numpy as np
import pandas as pd
from inventory import FAM, PID, KEY, WORK, check, write, sha, date, raw, read
from paths import clipped, zscore, adjusted

OUT=WORK/"serum_acquisition"
VISITS=(m.co.FIRST,m.co.AWAY)


def hours(t,z):
    out={}
    for i,stage in enumerate(VISITS):
        q=z.loc[z.research_stage.eq(stage)]
        v=q.loc[~q.duplicated(PID,keep=False)].set_index(PID).reindex(t.index)
        w=v.collection_timestamp
        check(w.notna().all() and date(v.collection_date).eq(t["y"+str(i)]).all()
              and w.dt.tz_localize(None).dt.normalize().eq(t["y"+str(i)]).all(),"local day")
        out["h"+str(i)]=w.dt.hour+w.dt.minute/60.+w.dt.second/3600.
    return pd.DataFrame(out,index=t.index)


def draw(t):
    z=read(raw("lipid"),KEY+["collection_date","collection_timestamp"],t)
    hour=hours(t,z.loc[z.cohort.eq("10k")])
    length=hour.h1-hour.h0
    summary=dict(quantiles=np.quantile(hour,[.1,.5,.9],axis=0).tolist(),paired=float(hour.h0.corr(hour.h1)),
                 within2=int(length.abs().le(2).sum()),median_gap=float(length.abs().median()))
    v=t.join(hour)
    c=a.designs(v)
    h=hour.to_numpy(float)-10.
    clock=np.column_stack([h,h*h])
    checks={"hour":np.column_stack([c["basic"],clock]),"hour_risk":np.column_stack([c["combined"],clock]),
            "hour_coverage":np.column_stack([c["duration_coverage"],clock]),
            "hour_all":np.column_stack([c["combined_timing"],clock])}
    rows={k:a.test(v,z) for k,z in checks.items()}
    take=length.abs().le(2)
    rows["matched"]=a.test(v.loc[take],c["basic"][take])
    return summary,rows


def scans(t,z):
    use=z.stool.notna()&z.later.notna()
    q=t.loc[use].dropna(subset=a.SIZE)
    source,_=ext.ph.read_clinical(q,"liver")
    for stage,which in zip(VISITS,("stool","later"),strict=True):
        field=z[which+"_date"]
        w=source.loc[source.research_stage.eq(stage)&source.date.eq(source[PID].map(field))]
        q=q.loc[q.index.isin(w[PID])]
    v=q.assign(base_sos=z.stool,base_sos_date=z.stool_date,
               wave2_sos=z.later,wave2_sos_date=z.later_date,y1=z.later_date)
    u=lc.add_qboxes(v).dropna(subset=lc.TECH+lc.DATES)
    both,stable=lc.quality(u)
    ok=both&u.tech_n0.eq(3)&u.tech_n2.eq(3)
    return u.loc[ok].assign(stable=stable.loc[ok])


def contrast(t,kind,technical,history,body):
    g,fam=pd.factorize(t[FAM])
    r=dict(n=len(t),nf=len(fam))
    if len(fam)<m.MIN:
        return r
    c=m.covariates(t)
    if history:
        c=np.column_stack([c,a.habits(t)])
    if body:
        c=np.column_stack([c,clipped(t[a.SIZE].to_numpy(float))])
    if technical:
        c=np.column_stack([c,t[lc.TECH+lc.DATES].to_numpy(float)])
    x,u=zscore(clipped(t[["x_predicted","micro"]].to_numpy(float))).T
    y=echo.measures(t,kind).T
    r["tests"]=m.f.series(c,x,u,y,g)
    if kind=="mean":
        e=t.sd0.to_numpy(float)**2/3.
        r["imprecision"]=echo.adjusted_error(c,x,u,t.sos0.to_numpy(float),zscore(t.sos2.to_numpy(float)),e)
    return r


def ultrasound(t):
    stats=dict(n=len(t),stable=int(t.stable.sum()),repeat=float(t.sos0.corr(t.sos2)),
               within=[float(t[k].median()) for k in ("sd0","sd2")],
               timing=float((t.y1-t.gut_date).dt.days.median()))
    models={}
    for k,q in [("all",t),("stable",t.loc[t.stable]),("survey_first",t.loc[t.question.lt(t.base_sos_date)])]:
        for name,flags in {"basic":("mean",False,False,False),"median":("median",False,False,False),
                           "technical":("mean",True,False,False),"size":("mean",False,True,True),
                           "full":("mean",True,True,True)}.items():
            models[k+"."+name]=contrast(q,*flags)
    return stats,models


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=ext.OUT/"estimates.json"
    t=m.locked()[0]
    u=a.enrich(t.loc[m.selected(t)]).dropna(subset=a.SIZE)
    hours0,blood=draw(u)
    print("DRAW",hours0)
    v,z,*_=ext.locked()
    scan,echoes=ultrasound(scans(a.enrich(v),z["sos"]))
    print("SCAN",scan)
    rows={**blood,**echoes}
    terms=[w["tests"][k] for w in rows.values() if "tests" in w for k in m.TESTS]
    for value,p in zip(terms,adjusted([r["joint"] for r in terms],size=len(rows)*3),strict=True):
        value["holm"]=float(p)
    for key,row in rows.items():
        if "tests" in row:
            v=row["tests"]
            print(key,row["n"],*[np.round([v[k][name] for name in ("ab","joint","holm")],6).tolist()
                                  for k in m.TESTS],row.get("imprecision",""))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),timing=sha(m.OUT/"estimates.json"),
                    echo=sha(Path(echo.__file__)),draw=hours0,scan=scan,rows=rows))
    print("SERUM ACQUISITION VERIFIED",sha(dest))


if __name__=="__main__":
    main()
