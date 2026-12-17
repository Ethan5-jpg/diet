"""Direct check of all survey visits, raw event lineage and eligible diaries."""
import pe_core as p
import pe_windows as w
import day_audit as da
from inventory import PID,KEY,DAY,shared,read,date,check
import numpy as np
import pandas as pd

EVENT=shared("food_events_clean")
FIELDS=["fiber_g","energy_kcal","density"]
MACRO=["lipid","protein","carbohydrate","sodium","alcohol"]


def events(t,days):
    keys=DAY+["qc_primary_eligible","food_category","calories_kcal_clean","dietary_fiber_g_clean"]
    nutrients=[k+("_mg" if k=="sodium" else "_g")+"_clean" for k in MACRO]
    x=read(EVENT,keys+nutrients,t)
    x["date"]=date(x.date)
    v=x.loc[x.qc_primary_eligible].merge(days[DAY],on=DAY,validate="many_to_one")
    v["category"]=v.food_category.astype("string").str.strip().fillna("unassigned")
    v=v.rename(columns={"calories_kcal_clean":"kcal","dietary_fiber_g_clean":"fiber",
                        **dict(zip(nutrients,MACRO))})
    totals=v.groupby(DAY)[["kcal","fiber"]].sum().reindex(days.set_index(DAY).index)
    check(np.allclose(totals.to_numpy(),days[["energy_kcal","fiber_g"]].to_numpy()),"daily event totals")
    return v


def summaries(t,q,stage=p.co.AWAY,lo=None,hi=None,minimum=3,parity=None):
    shift=(q.date-q[PID].map(t.y1)).dt.days
    keep=q.research_stage.eq(stage)
    if lo is not None:
        keep&=shift.ge(lo)
    if hi is not None:
        keep&=shift.le(hi)
    v=q.loc[keep].sort_values([PID,"date"])
    if parity is not None:
        v=v.loc[v.groupby(PID).cumcount()%2==parity]
    rows=v.groupby(PID).agg(start=("date","min"),end=("date","max"),days=("date","size"),
                             density=("density","mean"),kcal=("energy_kcal","mean"),grams=("fiber_g","mean"))
    rows["ratio"]=1000.*rows.grams/rows.kcal
    ok=rows.days.ge(minimum)&(rows.end-rows.start).dt.days.le(90)
    return rows.loc[ok].reindex(t.index)


def questionnaire(t):
    fields=[x for k in p.co.FOODS for x in p.co.fields(k)]
    v=read(p.co.FORM,KEY+["collection_date",p.co.STABLE,*fields],t)
    v=v.loc[v.cohort.eq("10k")].copy()
    v["when"]=date(v.collection_date)
    v["ok"]=p.co.quantities(v).notna().sum(axis=1)>=4
    v["hist"]=v[p.co.STABLE].isin([0,1,2])
    later=v.when.gt(v[PID].map(t.gut_date))
    before=v.when.lt(v[PID].map(t.y1))
    out={}
    for stage,u in v.groupby("research_stage"):
        if u[PID].nunique()>=10:
            out[str(stage)]={k:p.count(x.loc[u.index].groupby(u[PID]).any())
                for k,x in dict(any=v.when.notna(),valid=v.ok,history=v["hist"],new=v.ok&later,
                                pre=v.ok&later&before,posthistory=v["hist"]&later).items()}
    for key,ok in (("total",later&v.ok),("prior",later&before&v.ok),("history",later&v["hist"])):
        out[key]=p.count(v.loc[ok,PID].drop_duplicates().notna())
    return out


def audit(t,q):
    v=read(p.co.EVENTS,KEY+["collection_date","weight_g","calories_kcal","dietary_fiber_g"],t)
    v=v.loc[v.cohort.eq("10k")].copy()
    v["date"]=date(v.collection_date)
    ok=v.calories_kcal.between(0,3000)&v.weight_g.between(0,2400)&v.dietary_fiber_g.ge(0)
    v["valid"]=ok
    raw=v.groupby([PID,"date"]).agg(kcal=("calories_kcal","sum"),ok=("valid","all"),
           fiber=("dietary_fiber_g","sum"),items=("valid","size")).reset_index()
    raw=raw.loc[raw.kcal.between(500,4000)&raw.ok].copy()
    check(not q.duplicated([PID,"date"]).any(),"two eligible visits on same day")
    merged=raw.merge(q[[PID,"date","fiber_g","energy_kcal"]],on=[PID,"date"],how="left",validate="one_to_one")
    merged["matches"]=np.isclose(merged.fiber,merged.fiber_g)&np.isclose(merged.kcal,merged.energy_kcal)
    ref=merged[PID].map(t.y1)
    ans={}
    for k,s in (("pre",merged.date.lt(ref)),("post",merged.date.ge(ref))):
        m=merged.loc[s]
        ok=m.matches
        ans[k]=[p.count(m.groupby(PID).size().ge(3)),p.count(m.groupby(PID).matches.sum().ge(3)),
                int(len(m)) if len(m)>=10 else "<10",p.count(ok)]
    stage={str(k):int(n) for k,n in v.groupby("research_stage")[PID].nunique().items() if n>=10}
    return dict(stages=stage,coverage=ans)


def main():
    p.prepare()
    p.result("pe_windows")
    r=p.cohort()
    t=r.t
    q=da.daily(t)
    survey=questionnaire(t)
    print("FORMS",survey,flush=True)
    raw=audit(t,q)
    print("RAW valid days and matched",raw,flush=True)
    dx=summaries(t,q)
    ok=dx.density.notna().to_numpy()
    v=t.loc[ok]
    a=q.loc[q[PID].isin(v.index)&q.research_stage.eq(p.co.AWAY)]
    m=events(v,a)
    supp=m.groupby("category")[PID].nunique()
    info={str(k):int(v) for k,v in supp.items() if v>=10}
    ratio=dx.loc[ok].density
    print("N",len(v),int(r.d[ok].sum()),len(set(r.g[ok])),p.nums(ratio.mean(),ratio.std()),flush=True)
    print("CATEGORY",info)
    meta=dict(n=len(v),nf=int(v[p.FAM].nunique()),changed=int(r.d[ok].sum()),
             kcal=float(dx.loc[ok].kcal.mean()),fiber=float(dx.loc[ok].grams.mean()),
             density=float(ratio.mean()),density_sd=float(ratio.std()),
             gap=float((dx.loc[ok].start-v.question).dt.days.median()))
    print("DESCRIBE",meta)
    p.write(__file__,dict(survey=survey,raw=raw,categories=info,strict=meta,event_hash=p.sha(EVENT)),
            ["pe_windows"])


if __name__=="__main__":
    main()
