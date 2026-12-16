"""Audit actual dated coverage of every input to the two fitted profiles.

Count participants independently in each window. Use every visit in the
serum file, and each QC-qualified selected CGM connection from either exam.
A CGM interval that touches stool day is not strictly after the stool.
Small cells are masked in the terminal. No per-person values are saved.
    python -B profiles/fiber_assay_dates.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_anchor as a
import fiber_forward as f
import fiber_calendar as fc
import phenotypes as ph
import numpy as np
import pandas as pd
from inventory import FAM, WORK, KEY, PID, check, sha, write, read, raw

OUT=WORK/"fiber_assay_dates"


def intervals(start,end,first,last,stool):
    check((start<=end).all() and (first<=last).all() and (last<stool).all(),"date order")
    lo=(start-stool).dt.days
    hi=(end-stool).dt.days
    groups=dict(before_diary=end.lt(first),touches_diary=start.le(last)&end.ge(first)&end.lt(stool),
                after_diary=start.gt(last)&end.lt(stool),touches_stool=lo.le(0)&hi.ge(0),
                short=lo.between(1,89),target=lo.ge(90)&hi.le(1095),long=lo.ge(90)&hi.gt(1095))
    check((np.sum(list(groups.values()),axis=0)==1).all(),"unique time band")
    groups.update(before=hi.lt(0),after=lo.gt(0))
    return groups


def summarize(d,t,cols,held):
    start,end=t.begin,t.end
    z=d.reindex(t[PID])
    z.index=t.index
    bands=intervals(start,end,z["first"],z["last"],z.gut_date)
    present=np.isfinite(t[cols].to_numpy(float))
    use=present.mean(axis=1)>=s.MIN_FRACTION
    ans={}
    for k,flag in bands.items():
        people=t.loc[flag&use,PID].unique()
        select=d.index.isin(people)
        by=t.loc[flag,cols].notna().groupby(t.loc[flag,PID],observed=True).any().sum()
        ans[k]=dict(n=len(people),nf=int(d.loc[select,FAM].nunique()),
                    held=int((select&held).sum()),any=int(t.loc[flag&present.any(1),PID].nunique()),
                    max_field=int(by.max()),all_fields=int(t.loc[flag&present.all(1),PID].nunique()))
    old=set(t.loc[bands["before"]&use,PID])
    paired={key:len(old&set(t.loc[bands[key]&use,PID])) for key in ("after","target")}
    return dict(columns=len(cols),bands=ans,paired=paired)


def serum(d,cols):
    names=[k.split(":",1)[1] for k in cols]
    z=fc.assay(d,"lipid",names)
    check(len(names)==len(cols) and set(fc.LIPID)<=set(names),"lipid coverage")
    return z.assign(begin=z.date,end=z.date),names


def glucose(d,cols):
    """Link per-connection fields to the qualified days of that same connection."""
    base=[k for k in cols if ":" not in k]
    names=[k.split(":",1)[1] for k in cols if ":" in k]
    check(set(base)<=set(fc.CGM),"connection features")
    src=ph.cgm(d)
    data=read(raw("cgm"),KEY+["connection_id",*names],d)
    data=data.loc[data.cohort.eq("10k")].copy()
    data["connection_id"]=data.connection_id.astype("string")
    for k in names:
        value=pd.to_numeric(data[k],errors="coerce").astype(float)
        data[k]=value.where(np.isfinite(value))
    key=[PID,"connection_id"]
    exams=[]
    for stage,pre in [("00_00_visit",""),(ph.AWAY,"wave2_")]:
        z=src[[pre+k for k in ["startCGM","endCGM","connection_id","device",*base]]].copy()
        z.columns=["begin","end","connection_id","device",*base]
        z=z.dropna(subset=["begin","end","connection_id","device"])
        z["connection_id"]=z.connection_id.astype("string")
        z[PID]=z.index
        tab=ph.distinct(data.loc[data.research_stage.eq(stage)],key,names).reset_index()
        exams.append(z.reset_index(drop=True).merge(tab,on=key,how="left",validate="one_to_one"))
    return pd.concat(exams,ignore_index=True),base+names


def show(v):
    return str(v) if not 0<v<10 else "<10"


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=a.OUT/"estimates.json"
    ref=s.get(parent)
    check(ref["code"]==sha(Path(a.__file__)),"anchor versions")
    d,_,tr,ev,ab,_=f.input_data()
    t=d.loc[tr]
    y=s.training_panel(d.loc[d.role.eq("discovery")]).loc[t.index]
    spec=a.profiles(t,y,a.training_score(t,ab[tr]))
    check(s.fingerprint(spec)==ref["training"]["hash"],"assay set")
    w=d.loc[fc.eligible(d)]
    counts={}
    for k,provider in zip(a.TRAITS,(serum,glucose),strict=True):
        tab,names=provider(w,spec[(k,"fiber")][0])
        counts[k]=summarize(w,tab,names,ev.loc[w.index])
        page=counts[k]
        print("COVERAGE",k,len(w),len(names),"n nf held any max_field complete")
        for clock,v in page["bands"].items():
            print(k,clock,*[show(value) for value in v.values()])
        print(k,"paired",*[show(value) for value in page["paired"].values()])
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),eligible=len(w),counts=counts))
    print("DATES VERIFIED",sha(dest))


if __name__=="__main__":
    main()
