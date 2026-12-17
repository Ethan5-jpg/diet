"""Clock first. Fixed PE and triad, two survey waves, every valid diary day.

Show counts only for supported groups. Separately check raw event days for
logged exposure that could be missed by the quality-controlled daily table.
"""
import pe_core as p
import day_audit as da
import numpy as np
import pandas as pd
from inventory import PID,KEY,check,date,read
from serum_cohort import FIRST,AWAY,EVENTS,STABLE,FORM


def schedule(t,q):
    key=q[PID]
    day=q.date
    a,b,c,d=[key.map(t[n]) for n in ("y0","gut_date","y1","gut2_date")]
    return dict(any=day.notna(),first=q.research_stage.eq(FIRST),last=q.research_stage.eq(AWAY),
        preblood=day.lt(a),pregut=day.lt(b),middle=day.gt(b)&day.lt(c),
        prelast=day.lt(c),last90=day.lt(c)&day.ge(c-pd.Timedelta(days=90)),
        same=day.eq(c),after=day.gt(c),after90=day.gt(c)&day.le(c+pd.Timedelta(days=90)),
        beforegut2=day.gt(b)&day.lt(d),aftergut2=day.gt(d),
        chain=day.gt(b)&day.lt(d)&d.lt(c))


def diet(t,q):
    out={}
    for tag,sel in schedule(t,q).items():
        v=q.loc[sel].groupby(PID).date.agg(["min","max","size"]).reindex(t.index)
        small=(v["max"]-v["min"]).dt.days.le(90)
        ok=v["size"].ge(3)&small
        r=dict(one=p.count(v["size"].ge(1)),three=p.count(ok),week=p.count(v["size"].ge(7)&small))
        if ok.sum()>=10:
            r.update(days=float(v.loc[ok,"size"].median()),
                     first=float((v["min"]-t.y1)[ok].dt.days.median()),
                     last=float((v["max"]-t.y1)[ok].dt.days.median()))
        out[tag]=r
    return out


def raw_days(t):
    v=read(EVENTS,KEY+["collection_date","calories_kcal","dietary_fiber_g"],t)
    ok=v.cohort.eq("10k")&v.calories_kcal.gt(0)&v.dietary_fiber_g.ge(0)
    v=v.loc[ok].copy()
    v["date"]=date(v.collection_date)
    w=v.groupby([PID,"research_stage","date"],as_index=False).calories_kcal.sum()
    return w.loc[w.calories_kcal.between(500,4000)]


def q2(t,recipe):
    v=p.co.survey(t,AWAY)
    later=p.ex.predict(v,recipe)
    valid=later.notna()&v.question.gt(t.gut_date)
    return v,later.where(valid)


def examine(t,recipe):
    v,later=q2(t,recipe)
    good=later.notna()
    clean=v[STABLE].isin([0,1,2])&v.question.gt(t.gut_date)
    stats=dict(n=len(t),family=t[p.FAM].nunique(),q2=p.count(good),
        before=p.count(good&v.question.lt(t.y1)),same=p.count(good&v.question.eq(t.y1)),
        after=p.count(good&v.question.gt(t.y1)),second_history=p.count(clean),
        follow_stool=p.count(t.gut2_date.gt(t.gut_date)),M2_before=p.count(t.gut2_date.lt(t.y1)),
        delta=(v.question-t.y1)[good].dt.days.quantile([.25,.5,.75]).tolist() if good.sum()>=10 else None)
    q=da.daily(t)
    return dict(meta=stats,daily=diet(t,q),raw=diet(t,raw_days(t)))


def main():
    p.prepare()
    mapping=p.check_codes()
    r=p.cohort()
    print("PE",len(r.t),r.nf,r.names,p.nums(r.baseline["gap"]["beta"]),flush=True)
    print("CODES",mapping)
    rate=float(r.t[STABLE].eq(2).sum()/r.d.sum())
    share="over90" if rate>.90 else "other"
    print("CHANGE",share,"illness",p.count(r.t[STABLE].eq(1)),flush=True)
    recipe=r.parts[4]["predicted"]
    same=examine(r.t,recipe)
    ext,_=p.co.locked()
    pool=ext.loc[ext.gut_date.notna()&ext.gut_date.lt(ext.y1)&ext.y0.lt(ext.gut_date)]
    full=examine(pool,recipe)
    print("STRICT",same["meta"])
    print("POOL",full["meta"])
    for k,row in same["daily"].items():
        print(k,*row.values(),"raw3",same["raw"][k]["three"],"pool3",full["daily"][k]["three"])
    print("HISTORY",p.count(r.t[STABLE].eq(0)),p.count(r.d==1))
    p.write(__file__,dict(mapping=mapping,names=r.names,replay=r.baseline,category=share,
            strict=same,pool=full),files=(p.META,p.MAP))


if __name__=="__main__":
    main()
