"""Are tagged and untagged food recordings genuinely prospective?

No visit is assigned to unlabelled events. Count date windows and concordance
only for those events. Verify all serum visits, including those not used by
the paired analysis, against dates of documented daily records and first stool.
"""
import pe_core as p
import pe_records as rec
import numpy as np
import pandas as pd
from inventory import PID,FAM,KEY,DAY,check,read,raw,date,shared


def aggregate(v):
    d=v.loc[v.cohort.eq("10k")].copy()
    d["date"]=date(d.collection_date)
    good=d.calories_kcal.between(0,3000)&d.weight_g.between(0,2400)&d.dietary_fiber_g.ge(0)
    dt=pd.to_datetime(d.collection_timestamp,utc=True,errors="coerce")
    wall=dt.dt.tz_convert("Asia/Jerusalem").dt.tz_localize(None)
    d["complete"]=good
    d["clock"]=d.date.eq(date(d.local_timestamp))&d.date.eq(wall.dt.normalize())
    d["duplicated"]=d.duplicated([PID,"date","collection_timestamp","food_id"],keep=False)
    d["stamped"]=wall
    v=d.groupby([PID,"date"]).agg(kcal=("calories_kcal","sum"),fiber=("dietary_fiber_g","sum"),
         n=("complete","size"),qc=("complete","all"),clocks=("clock","all"),
         repeat=("duplicated","any"),first=("stamped","min"),last=("stamped","max")).reset_index()
    v["span"]=(v["last"]-v["first"]).dt.total_seconds()/3600.
    ok=v.kcal.between(500,4000)&v.qc
    v["strong"]=ok&v.clocks&~v.repeat&v.span.ge(6)&v.n.ge(3)
    return v.loc[ok].copy()


def windows(t,v):
    first=v[PID].map(t.gut_date)
    day=v.date
    ref=v[PID].map(t.y1)
    lag=(day-ref).dt.days
    return dict(before_first=day.lt(first),mid=day.gt(first)&lag.lt(0),
        near=lag.between(-90,-1),before30=lag.between(-30,-1),
        after=lag.between(1,90),same=lag.eq(0),remainder=lag.gt(90))


def support(v,mask,t):
    a=v.loc[mask]
    agg=a.groupby(PID).date.agg(["min","max","size"])
    take=agg["size"].ge(3)
    compact=take&(agg["max"]-agg["min"]).dt.days.le(90)
    out=dict(people=p.count(agg["size"].gt(0)),three=p.count(take),close=p.count(compact))
    if take.sum()>=10:
        out.update(lead=float((agg.loc[take,"max"]-t.y1.reindex(agg.index[take])).dt.days.median()))
    return out


def raw_audit(t):
    v=read(p.co.EVENTS,KEY+["collection_date","collection_timestamp","local_timestamp","food_id",
       "calories_kcal","weight_g","dietary_fiber_g"],t)
    a=aggregate(v)
    q=rec.da.daily(t)
    a=a.merge(q[[PID,"date","energy_kcal","fiber_g"]],on=[PID,"date"],how="left",validate="one_to_one")
    agree=np.isclose(a.kcal,a.energy_kcal)&np.isclose(a.fiber,a.fiber_g)
    out={}
    for k,mask in windows(t,a).items():
        stats={}
        for label,x in (("raw",mask),("clean",mask&a.strong),("clock",mask&a.clocks),
                        ("match",mask&agree),("both",mask&a.strong&agree)):
            stats[label]=support(a,x,t)
        out[k]=stats
        print("WINDOW",k,*[str(x["three"])+"/"+str(x["close"]) for x in stats.values()],
              stats["raw"].get("lead","."),flush=True)
    return out


def assay_fields(names):
    check(all(k.startswith("lipid:") for k in names),"lipid annotation")
    return [k.split(":",1)[1] for k in names]


def calendar(r):
    t,_=rec.da.cohort()
    t=t.loc[~t[FAM].isin(r.t[FAM])]
    fields=assay_fields(r.names)
    v=read(raw("lipid"),KEY+["collection_date",*fields],t)
    v=v.loc[v.cohort.eq("10k")].copy()
    v["date"]=date(v.collection_date)
    valid=np.isfinite(v[fields].to_numpy(float)).sum(1)>=4
    v=v.loc[valid&v.date.notna()&~v.duplicated([PID,"date"],keep=False)]
    q=rec.da.daily(t)
    q=q.loc[q[PID].isin(v[PID])]
    survey=p.co.survey(t)
    hist=survey[p.co.STABLE].isin([0,1,2])&survey.question.lt(t.gut_date)
    data={}
    for stage,u in v.groupby("research_stage"):
        if u[PID].nunique()<10:
            continue
        m=u.groupby(PID).date.min()
        a=q.loc[q[PID].isin(m.index)]
        y=a[PID].map(m)
        z=a[PID].map(t.gut_date)
        h=a[PID].map(hist)
        def count_rows(sel):
            b=a.loc[sel].groupby(PID).date.nunique()
            return p.count(b.ge(3))
        inside=m.gt(t.gut_date.reindex(m.index))
        follow=(y-z).dt.days.between(1,1095)
        during=a.date.gt(z)&a.date.lt(y)&follow
        early=a.date.lt(z)&follow
        prior=(a.date- y).dt.days.between(1,90)&a.date.lt(z)
        row=dict(n=len(m),future=p.count(inside),any_direct=count_rows(early|during),
                 early=count_rows(early&h),middle=count_rows(during&h),prior=count_rows(prior&h),
                 two_visits=p.count(v.groupby(PID).date.nunique().reindex(m.index).ge(2)))
        data[str(stage)]=row
        print("SERUM",stage,row,flush=True)
    return data


def main():
    p.prepare()
    p.result("pe_records")
    r=p.cohort()
    o=raw_audit(r.t)
    c=calendar(r)
    p.write(__file__,dict(raw=o,serum=c),["pe_records"])


if __name__=="__main__":
    main()
