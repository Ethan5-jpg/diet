"""Newly reported five-year diet changes beyond the paired-stool subset.

Include all age- and sex-eligible households without a repeat serum visit.
Two nonoverlapping diaries or two comparable surveys suffice here. Do not
require a second stool. A change in reporting has no exact onset date.
"""
import pe_core as p
import pe_records as rec
import pe_sources as src
import pe_cooked as ck
import pe_stats as st
from inventory import PID,FAM,check
import numpy as np
import pandas as pd

TARGET=("density","grams","kcal","veg","plant4","bread","whole","fruit","nuts","pulse")


def pool():
    host,fam=p.co.family_map()
    hold=p.co.serum_dates()
    mask=~fam.loc[host.index].isin(fam.loc[hold.index])
    use=mask&host.age_calendar_years.notna()&host.sex_code.isin([0,1])
    h=host.loc[use].copy()
    h[FAM]=fam.reindex(h.index)
    check(not set(h[FAM])&set(fam.loc[hold.index]),"repeat PE family")
    q0,q1=[p.co.survey(h,stage) for stage in (p.co.FIRST,p.co.AWAY)]
    p0,p1=[p.ex.diary(h,stage) for stage in (p.co.FIRST,p.co.AWAY)]
    return h,q0,q1,p0,p1


def subsets(q0,q1,p0,p1):
    a=q0[p.co.STABLE]
    b=q1[p.co.STABLE]
    hist=a.isin([0,1,2])&q0.question.notna()
    both=hist&b.isin([0,1,2])&(q1.question-q0.question).dt.days.between(180,1826)
    early=(q0.question-p0["first"]).dt.days.abs().le(180)
    late=(q1.question-p1["first"]).dt.days.abs().le(180)
    logs=p0["last"].lt(p1["first"])&early&hist
    timed=logs&both&late&q1.question.gt(p0["last"])
    return dict(past=logs,past_strict=logs&q0.question.lt(p0["first"]),
                repeated=timed,new=timed&a.eq(0),before=timed&a.eq(0)&q1.question.lt(p1["first"]),
                question=both&a.eq(0),persistent=both&a.ne(0))


def foods(h,sel,diaries):
    # No stool-date criterion in this auxiliary diet analysis.
    t=h.loc[sel].copy()
    t["gut_date"]=pd.NaT
    v=rec.da.daily(t)
    blocks=[]
    for i in range(0,len(t),500):
        u=t.iloc[i:i+500]
        days=v.loc[v[PID].isin(u.index)]
        ev=rec.events(u,days)
        items=[]
        for stage in (p.co.FIRST,p.co.AWAY):
            a=days.loc[days.research_stage.eq(stage)]
            b=ev.loc[ev.research_stage.eq(stage)]
            f=src.source_table(u,a,b).filter(regex="^fiber_").rename(columns=lambda c:c[6:])
            f=f.join(a.groupby(PID).agg(density=("density","mean"),kcal=("energy_kcal","mean"),
                                        grams=("fiber_g","mean")))
            items.append(f.loc[:,list(TARGET)])
        blocks.append(items)
    result=[]
    for j,y in enumerate(diaries):
        x=pd.concat([row[j] for row in blocks])
        check(np.allclose(x.density,y.loc[x.index,"fiber"]) and np.isfinite(x).all().all(),"diary totals")
        result.append(x.reindex(h.index))
    return result


def analyze(h,q0,q1,p0,p1,signals):
    d0=q0[p.co.STABLE].ne(0).astype(float)
    d1=q1[p.co.STABLE].ne(0).astype(float)
    a,b=foods(h,signals["past"],[p0,p1])
    qa,qb=p.co.quantities(q0),p.co.quantities(q1)
    out={}
    tests=[]
    for k,sel in signals.items():
        prior=k.startswith("past")
        form=k in ("question","persistent")
        d=d0 if prior else d1
        x,y=(qa,qb) if form else (a,b)
        u,v=(q0.question,q1.question) if form else (p0["first"],p1["first"])
        delta=(v-u).dt.days/365.25
        age=h.age_calendar_years
        yr=(u-pd.Timestamp("2019-01-01")).dt.days/365.25
        c=np.c_[np.ones(len(h)),age,h.sex_code,yr,np.cos(2*np.pi*yr),np.sin(2*np.pi*yr),delta]
        if k=="repeated":
            c=np.c_[c,d0]
        if not form:
            c=np.c_[c,p0.days,p1.days]
        num=[p.count(sel&d.eq(j)) for j in (0,1)]
        print("POOL",k,num,flush=True)
        out[k]=dict(count=num,rows={})
        for key in x.columns:
            ok=sel&x[key].notna()&y[key].notna()
            if min((ok&d.eq(i)).sum() for i in (0,1))<15:
                continue
            g=p.groups(h.loc[ok,FAM])
            m=d[ok].to_numpy()
            w=x.loc[ok,key].to_numpy(float)
            z=y.loc[ok,key].to_numpy(float)
            if np.std(z-w)<1.e-8:
                continue
            ctl=c[ok].astype(float)
            row=dict(n=[int(sum(m==i)) for i in (0,1)],nf=int(g.max()+1),
                     years=float(delta.loc[ok].median()))
            for j,name in enumerate(("no","yes")):
                use=m==j
                row[name]=[float(w[use].mean()),float(z[use].mean()),
                           float(np.mean(np.abs(z[use]-w[use]))),float((z[use]>w[use]).mean())]
            for label,target in (("difference",z-w),("size",abs(z-w))):
                if np.std(target)<1.e-8:
                    continue
                row[label]=st.test(ctl,m,target,g)[0]
                tests.append(row[label])
            out[k]["rows"][key]=row
    p.st.correct(tests,"holm")
    return out


def main():
    p.prepare()
    p.result("pe_switch")
    p.result("pe_sources")
    h,q0,q1,p0,p1=pool()
    signals=subsets(q0,q1,p0,p1)
    rows=analyze(h,q0,q1,p0,p1,signals)
    for k,r in rows.items():
        for tag,u in r["rows"].items():
            if tag not in ("density","veg","plant4","bread","whole",ck.COOK,ck.RAW) and k not in ("new","question"):
                continue
            a=u["difference"]
            b=u.get("size",{})
            print(k,tag,u["n"],u["nf"],p.nums(u["years"],*u["no"],*u["yes"],
                a["beta"],*a["ci"],a["p"],a["holm"],b.get("p",1.),b.get("holm",1.)))
    p.write(__file__,rows,["pe_switch","pe_sources"])


if __name__=="__main__":
    main()
