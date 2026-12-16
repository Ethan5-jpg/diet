"""Require two separated follow-up blood tests after stool and one pre-diary.

Track routine TG alongside glucose. Compare earlier/later levels and changes
on identical scales using first and last distinct tests. Two post-stool
observations do not turn routine labs into serum molecular measurements.
    python -B profiles/fiber_lab_visits.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_calendar as fc
import fiber_forward as f
import numpy as np
import pandas as pd
from inventory import PID, FAM, WORK, check, sha, write
from paths import clipped, zscore, adjusted
from phenotypes import read_clinical

OUT=WORK/"fiber_lab_visits"
LAB=("tg","glu")
WINDOWS=(90,180)
MODELS=("common","size_diet")
CLOCKS=("pre","first","last","first_cond","last_cond","last_both","change_pre","change_after")


def select(d,daily,labels,min_span):
    check(not daily.duplicated([PID,"date"]).any(),"non-unique patient-day")
    take=daily[list(labels)].gt(0).all(1)&np.isfinite(daily[list(labels)]).all(1)
    t=daily.loc[take&daily[PID].isin(d.index)]
    pre=(t[PID].map(d["first"])-t.date).dt.days.between(1,730)
    post=(t.date-t[PID].map(d.gut_date)).dt.days.between(90,1095)
    def pick(mask,asc):
        return t.loc[mask,[PID,"date",*labels]].sort_values("date",ascending=asc).drop_duplicates(PID).set_index(PID)
    frames=(pick(pre,False),pick(post,True),pick(post,False))
    a,b,c=(z.reindex(d.index) for z in frames)
    ok=a.date.notna()&(c.date-b.date).dt.days.ge(min_span)
    return ok,[t.loc[ok] for t in (a,b,c)]


def estimates(c,x,m,v,g):
    check(v.shape==(len(g),3) and np.isfinite(v).all() and (v>0).all(),"paired lab tests")
    y=np.log(v)
    y=np.clip(y,*np.quantile(y,[.01,.99]))
    prior,first,last=((y-y.mean(0))/y[:,2].std(ddof=1)).T
    raw=[prior,first,last,first,last,last,last-prior,last-first]
    base=np.column_stack([c,prior])
    designs=[c,c,c,base,base,np.column_stack([base,first]),c,c]
    outcome={k:f.coefficients(a,x,m,z,g) for k,a,z in zip(CLOCKS,designs,raw,strict=True)}
    for r,k in [("change_pre","pre"),("change_after","first")]:
        check(abs(outcome[r]["ab"]+outcome[k]["ab"]-outcome["last"]["ab"])<1.e-8,
              "time decomposition")
    return outcome


def panel(d,daily,keys,span):
    ok,records=select(d,daily,keys,span)
    t=d.loc[ok]
    g,ids=pd.factorize(t[FAM])
    info=dict(n=len(t),nf=len(ids))
    if len(ids)<f.MIN:
        return info
    z=pd.DataFrame(dict(later_date=records[2].date,diary_date=records[0].date),index=t.index)
    first=records[1].date
    gap=[t["first"]-z.diary_date,first-t.gut_date,z.later_date-first]
    core=np.column_stack([f.covariates(t,z,"diary"),gap[1].dt.days/365])
    more=clipped(t[["base_bmi","base_waist","upf","carb","protein","sodium"]].to_numpy(float))
    ext=np.column_stack([core,more,t[s.MED].to_numpy(float)])
    x,m=zscore(clipped(t[["fiber","m_fwd"]].to_numpy(float))).T
    result={}
    for label,c in zip(MODELS,(core,ext),strict=True):
        for k in keys:
            v=np.column_stack([a[k].to_numpy(float) for a in records])
            result[label+"_"+k]=estimates(c,x,m,v,g)
    return dict(**info,days=[float(a.dt.days.median()) for a in gap],estimates=result)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=f.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(f.__file__)),"timing inputs")
    d,cal,tr,ev,*_=f.input_data()
    ok=ev&d[s.NUTRIENTS+s.MED].notna().all(1)
    for k in ("bmi","waist"):
        ok &= d["base_"+k].gt(0)&d["base_"+k+"_date"].lt(d.gut_date)
    t=d.loc[ok]
    daily=fc.daily(read_clinical(t,"blood")[0],LAB)
    results={str(span)+"_"+str(len(keys)):panel(t,daily,keys,span)
             for span in WINDOWS for keys in (LAB[:1],LAB)}
    tests=[v for row in results.values() for vals in row.get("estimates",{}).values()
           for v in vals.values()]
    size=len(CLOCKS)*len(MODELS)*len(WINDOWS)*(len(LAB)+1)
    for v,h in zip(tests,adjusted([m["joint"] for m in tests],size=size),strict=True):
        v["holm"]=float(h)
    print("TESTS",len(tests),size,CLOCKS)
    for label,row in results.items():
        print(label,row["n"],row["nf"],row.get("days"))
        for model,points in row.get("estimates",{}).items():
            print(label,model," ".join("%+.4f/%.3g"%(w["ab"],w["holm"]) for w in points.values()))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),planned=size,results=results))
    print("LAB VISITS VERIFIED",sha(dest))


if __name__=="__main__":
    main()
