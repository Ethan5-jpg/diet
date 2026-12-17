"""Sensitivity of the post-blood cooked-vegetable item weight finding.

Use the food-product label, fallback short label and a cooked/other contrast
on common participants. Unknown preparation is retained as its own category.
Examine support and household influence before interpreting effect estimates.
"""
import pe_core as p
import pe_preparation as prep
import pe_cooked as ck
import pe_vegetable as veg
import pe_stats as st
import numpy as np
import pandas as pd
from inventory import check,PID


def panel(r):
    frame,meta=prep.attach(r)
    q=veg.daily(r.t,p.co.AWAY)
    h=veg.means(r.t,q)
    take=h.days.ge(3)
    t=r.t.loc[take]
    days=q.loc[q[PID].isin(t.index)].sort_values([PID,"date"])
    a=prep.events(t,days)
    main=frame["full"]
    g=main.hot_weight
    x=g.to_numpy(float)
    settings={"main":x,"energy":x,"basic":x,"log":np.log1p(x),
        "density":(1000*g/h.kcal).to_numpy(float),"positive":g.where(g.gt(0)).to_numpy(),
        "detected":g.gt(0).astype(float).where(g.notna()).to_numpy(),
        "week":g.where(h.days.ge(7)).to_numpy(),"no_medication":g.where(r.t.rx_lipids.eq(0)).to_numpy(),
        "other_reason":g.where(r.t[p.co.STABLE].ne(1)).to_numpy(),
        "trim2":g.where(g.rank(method="max",ascending=False)>2).to_numpy(),
        "rank":g.rank(method="average").to_numpy()}
    raw=np.stack([w.loc[r.t.index,r.names].to_numpy(float) for w in r.waves])
    settings["complete"]=np.where(np.isfinite(raw).all((0,2)),x,np.nan)
    for key in ("after","union","short"):
        settings[key]=frame[key].hot_weight.to_numpy(float)
    for i in (0,1):
        d=days.loc[days.groupby(PID).cumcount()%2==i]
        v=a.merge(d[p.DAY],on=p.DAY,validate="many_to_one")
        sub=prep.table(d,v)[0]
        settings["split"+str(i)]=sub.hot_weight.reindex(r.t.index).to_numpy(float)
    early=days.loc[days.date.gt(days[PID].map(t.y1))&days.date.lt(days[PID].map(t.gut2_date))]
    ids=early.groupby(PID).size()
    early=early.loc[early[PID].isin(ids[ids>=3].index)]
    sub=prep.table(early,a.merge(early[p.DAY],on=p.DAY,validate="many_to_one"))[0]
    settings["between"]=sub.hot_weight.reindex(r.t.index).to_numpy(float)
    return main,h,settings


def robustness(r,h,settings):
    rows={}
    tests=[]
    for tag,w in settings.items():
        ok=np.isfinite(w)
        d=r.d[ok]
        if min(d.sum(),len(d)-d.sum())<15 or len(d)<50:
            continue
        x=p.io.dosage(w[ok])
        z=p.io.dosage(r.a.raw[r.sel,3][ok])
        y=p.scaled(r.y[ok])
        g=p.groups(r.g[ok])
        c=r.c[ok]
        if tag=="basic":
            c=r.controls["basic"][ok]
        elif tag=="energy":
            v=h.loc[ok]
            c=np.c_[c,np.log(v.kcal),v.days,(v.start-r.t.loc[ok].y1).dt.days]
        for k in ("change","conditioned"):
            a=p.precov(c,d,y,k)
            b=p.series(y)[k]
            stat=ck.fit_influence(a,x,z,d,b,g)
            row=st.single(a,x,d,z,b,g)[0]
            check(np.isclose(stat["ordinary"]["beta"],row["gap"]["beta"]),"same slope")
            stat.update(n=len(x),positive=int((w[ok]>0).sum()),nf=int(g.max()+1),
                        stable=row["stable"],changed=row["changed"])
            tests.append(stat["ordinary"])
            rows[tag+"."+k]=stat
    p.st.correct(tests,"holm")
    return rows


def direct(r,a):
    z0=r.a.raw[r.sel,3]
    rows={}
    tests=[]
    for measure in ("weight","fiber","days"):
        x=a["hot_"+measure].to_numpy(float)
        cook=np.log1p(ck.codes(r.t)[ck.COOK])
        for name,v in (("salad",a["salad_"+measure]),("unknown",a["unknown_"+measure]),
                       ("other",a["without_"+measure]),("survey",cook)):
            u=np.asarray(v,dtype=float)
            ok=np.isfinite(x+u)
            g=p.groups(r.g[ok])
            d=r.d[ok]
            y=p.scaled(r.y[ok])
            w,other,z=p.io.dosage(np.c_[x,u,z0][ok]).T
            for k in ("change","conditioned"):
                c=p.precov(r.c[ok],d,y,k)
                h=ck.both(c,w,other,z,d,p.series(y)[k],g)
                tests.extend(h[n] for n in ("contrast","unique","own","alt"))
                h.update(n=len(g),r=float(np.corrcoef(w,other)[0,1]),
                        product=float(np.corrcoef(w*z,other*z)[0,1]))
                rows[".".join((measure,name,k))]=h
    p.st.correct(tests,"holm")
    return rows


def main():
    p.prepare()
    ref=p.result("pe_preparation")
    r=p.cohort()
    a,h,settings=panel(r)
    checks=robustness(r,h,settings)
    check(np.isclose(checks["main.change"]["ordinary"]["beta"],
               ref["rows"]["full.hot.weight"]["change"]["gap"]["beta"]),"same cooked label")
    for key,u in checks.items():
        v=u["ordinary"]
        print("ROB",key,u["n"],p.nums(u["stable"]["beta"],u["changed"]["beta"],
              v["beta"],v["p"],v["holm"],u["huber"],u["low"],u["high"],u["largest"],u["effective"]))
    b=direct(r,a)
    for key,u in b.items():
        print("DIFF",key,u["n"],p.nums(u["r"],u["product"],u["cooked"]["beta"],u["other"]["beta"]),
             *[p.nums(u[k]["beta"],u[k]["p"],u[k]["holm"]) for k in ("contrast","own","alt","unique")])
    p.write(__file__,dict(checks=checks,direct=b),["pe_preparation"])


if __name__=="__main__":
    main()
