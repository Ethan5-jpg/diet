"""Paired diet for small groups of *new* affirmative responses.

Use all logged portions in each of the two designated visits, outside repeat
serum households. In the date-only sensitivity, allow a dated response from
a non-visit questionnaire. Never change any assignment of a food recording.
"""
import pe_core as p
import pe_stats as st
import pe_longitudinal as ln
import pe_expanded as ex
from inventory import KEY,PID,DAY,FAM,read,date,check
import numpy as np
import pandas as pd

COL=p.co.STABLE
NUTRIENTS=("density","veg","plant4","bread","whole","grams","kcal")
UPF=["UPF_lower_pp","UPF_upper_pp"]


def dated(h,q0,p0,p1):
    """Closest unique dated report to later diary start in the observation window."""
    a=read(p.co.FORM,KEY+[COL,"collection_date"],h)
    a=a.loc[a.cohort.eq("10k")&a[COL].isin([0,1,2])].copy()
    a["question"]=date(a.collection_date)
    a["gap"]=(a.question-a[PID].map(p1["first"])).dt.days.abs()
    delta=(a.question-a[PID].map(q0.question)).dt.days
    ok=delta.between(180,1826)&a.gap.le(180)&a.question.gt(a[PID].map(p0["last"]))
    v=a.loc[ok]
    best=v.loc[v.gap.eq(v.groupby(PID).gap.transform("min"))]
    return best.loc[~best.duplicated(PID,keep=False)].set_index(PID).reindex(h.index)


def nutrients(h,sel,p0,p1):
    pair=ex.foods(h,sel,[p0,p1])
    src=read(p.co.FOOD,DAY+UPF+["energy_eligible","fiber_eligible"],h.loc[sel])
    v=src.loc[src.cohort.eq("10k")&src.energy_eligible&src.fiber_eligible]
    out=[]
    for table,stage,d in zip(pair,(p.co.FIRST,p.co.AWAY),(p0,p1),strict=True):
        a=v.loc[v.research_stage.eq(stage)]
        b=a.groupby(PID)[UPF].mean()
        check(np.allclose(a.groupby(PID).size(),d.loc[b.index,"days"]),"UPF windows")
        out.append(table.join(b))
    return out


def summary(pair,g,mask,positive,keys,c=None):
    out={}
    d=positive.astype(float)
    for name in keys:
        a,b=[f[name].to_numpy(float) for f in pair]
        ok=mask&np.isfinite(a+b)
        gg=p.groups(g[ok])
        counts=[int((ok&(d==j)).sum()) for j in (0,1)]
        if min(counts)<10:
            continue
        u,v=a[ok],b[ok]
        cat=d[ok]
        row=dict(n=counts,nf=int(gg.max()+1))
        for i,label in enumerate(("no","yes")):
            m=cat==i
            delta=(v-u)[m]
            row[label]=dict(first=float(u[m].mean()),last=float(v[m].mean()),
                change=ln.intercept(delta,p.groups(gg[m])),median=float(np.median(delta)))
        ctl=np.ones((len(u),1)) if c is None else c[ok]
        row["difference"]=st.test(ctl,cat,v-u,gg)[0]
        if c is None:
            diff=row["yes"]["change"]["beta"]-row["no"]["change"]["beta"]
            check(np.isclose(diff,row["difference"]["beta"]),"raw difference")
        out[name]=row
    return out


def main():
    p.prepare()
    p.result("pe_expanded")
    h,q0,q1,p0,p1=ex.pool()
    q2=dated(h,q0,p0,p1)
    flags=ex.subsets(q0,q1,p0,p1)
    near=ex.subsets(q0,q2,p0,p1)
    pair=nutrients(h,flags["past"],p0,p1)
    rows={}
    for k,flag,q in (("new",flags["new"],q1),("before",flags["before"],q1),("date",near["new"],q2)):
        rows[k]=summary(pair,h[FAM],flag.to_numpy(),q[COL].ne(0).to_numpy(),NUTRIENTS)
    # Follow the observed UPF signal in the reason-specific subgroup with both bounds.
    # This expanded panel overlaps the original stool pairs.
    gap=(p1["first"]-p0["first"]).dt.days/365.25
    yr=(p0["first"]-pd.Timestamp("2019-01-01")).dt.days/365.25
    c=np.c_[np.ones(len(h)),h.age_calendar_years,h.sex_code,gap,yr,np.cos(2*np.pi*yr),
            np.sin(2*np.pi*yr),p0.days,p1.days].astype(float)
    for i,k in ((1,"illness"),(2,"other")):
        mask=flags["past"]&q0[COL].isin([0,i])
        rows[k]=summary(pair,h[FAM],mask.to_numpy(),q0[COL].eq(i).to_numpy(),UPF,c)
    tests=[u["difference"] for table in rows.values() for u in table.values()]
    p.st.correct(tests,"holm")
    for k,table in rows.items():
        for name,item in table.items():
            a,b=item["no"],item["yes"]
            z=item["difference"]
            print(k,name,item["n"],item["nf"],p.nums(a["first"],a["last"],b["first"],b["last"],
                b["median"],*b["change"]["ci"],z["beta"],*z["ci"],z["p"],z["holm"]))
    p.write(__file__,rows,["pe_expanded"])


if __name__=="__main__":
    main()
