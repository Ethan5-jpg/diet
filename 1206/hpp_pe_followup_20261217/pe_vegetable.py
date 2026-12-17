"""Matched reported cooked portions and later vegetable-fiber measurements.

Use only pre-defined food categories. Diary vegetables are neither all cooked
nor all sources of vegetables. Composition checks hold non-vegetable or total
fiber fixed in otherwise fully crossed models. Timing is descriptive.
"""
import pe_core as p
import pe_stats as st
import pe_cooked as ck
import pe_records as rec
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from inventory import check,PID,DAY


def daily(t,stage):
    q=rec.da.daily(t)
    q=q.loc[q.research_stage.eq(stage)].copy()
    v=rec.events(t,q)
    veg=v.category.eq("Vegetables")
    group=v.loc[veg].groupby(DAY)["fiber"].sum()
    q=q.set_index(DAY)
    q["veg"]=group.reindex(q.index,fill_value=0.)
    q["vf"]=1000.*q.veg/q.energy_kcal
    check((q.vf<=q.density+1.e-7).all(),"vegetable fiber")
    return q.reset_index().sort_values([PID,"date"])


def means(t,q):
    v=q.groupby(PID).agg(density=("density","mean"),kcal=("energy_kcal","mean"),
        grams=("veg","mean"),fiber=("vf","mean"),start=("date","min"),end=("date","max"),days=("date","size"))
    v["other"]=v.density-v.fiber
    v["share"]=v.fiber/v.density
    return v.loc[(v.end-v.start).dt.days.le(90)].reindex(t.index)


def compare(r,v):
    cooked=ck.codes(r.t)[ck.COOK]
    raw=ck.codes(r.t)[ck.RAW]
    base=v.days.ge(3).to_numpy()
    choices=dict(cooked=np.log1p(cooked),raw=np.log1p(raw),remaining=v.other.to_numpy(),
        total=v.density.to_numpy(),plant=r.t.x_predicted.to_numpy())
    rows={}
    tests=[]
    diffs=[]
    for tag,val in choices.items():
        ok=base&np.isfinite(val)
        d=r.d[ok]
        g=p.groups(r.g[ok])
        x=p.io.dosage(val[ok])
        b=v.loc[ok].fiber.to_numpy()
        z=p.io.dosage(b)
        y=p.scaled(r.y[ok])
        m=p.io.dosage(r.a.raw[r.sel][ok,3])
        record={"n":len(g),"r":float(np.corrcoef(x,z)[0,1]),"rho":float(spearmanr(x,z).statistic),
                "r_product":float(np.corrcoef(x*m,z*m)[0,1])}
        for k,resp in p.series(y).items():
            c=p.precov(r.c[ok],d,y,k)
            u=ck.both(c,z,x,m,d,resp,g)
            # The first exposure is always the diary vegetable category.
            u["diary"]=u.pop("cooked")
            record[k]=u
            tests.extend([u["own"],u["alt"]])
            diffs.extend([u["contrast"],u["unique"]])
        rows[tag]=record
    p.st.correct(tests,"holm")
    p.st.correct(diffs,"holm")
    return rows


def stress(r,q):
    w=q[PID].map(r.t.y1)
    pick={"daily":q,"after":q.loc[q.date.gt(w)&(q.date-w).dt.days.le(90)],
          "week":q,"odd":q.loc[q.groupby(PID).cumcount()%2==0],"even":q.loc[q.groupby(PID).cumcount()%2==1],
          "before_M2":q.loc[q.date.gt(w)&q.date.lt(q[PID].map(r.t.gut2_date))],
          "other_reason":q,"complete_PE":q,"no_lipid":q}
    full=np.stack([v.loc[r.t.index,r.names].to_numpy(float) for v in r.waves])
    matching=np.isfinite(full).all(axis=(0,2))
    out={}
    tests=[]
    for tag,part in pick.items():
        h=means(r.t,part)
        m=7 if tag=="week" else 2 if tag in ("odd","even") else 3
        ok=h.days.ge(m).to_numpy()
        if tag=="other_reason":
            ok&=r.t[p.co.STABLE].ne(1).to_numpy(bool)
        if tag=="complete_PE":
            ok&=matching
        if tag=="no_lipid":
            ok&=r.t.rx_lipids.eq(0).to_numpy(bool)
        d=r.d[ok]
        if len(d)<50 or min(d.sum(),len(d)-d.sum())<15:
            continue
        y=p.scaled(r.y[ok])
        g=p.groups(r.g[ok])
        z=p.io.dosage(r.a.raw[r.sel][ok,3])
        c=r.c[ok]
        x=p.io.dosage(h.loc[ok].fiber.to_numpy(float))
        y0=y[:,0]
        a=p.series(y)["change"]
        choices={"density":(x,c),"prior":(x,np.c_[c,y0,y0*d])}
        if tag=="daily":
            choices.update(basic=(x,r.controls["basic"][ok]),
                energy=(x,np.c_[c,np.log(h.loc[ok].kcal),h.loc[ok].days,(h.loc[ok].start-r.t.loc[ok].y1).dt.days]),
                grams=(p.io.dosage(h.loc[ok].grams.to_numpy(float)),c),
                share=(p.io.dosage(h.loc[ok].share.to_numpy(float)),c))
        for label,(dose,control) in choices.items():
            row=ck.fit_influence(control,dose,z,d,a,g)
            v,u,s=st.single(control,dose,d,z,a,g)
            row["stable"]=v["stable"]
            row["changed"]=v["changed"]
            row.update(n=len(g),nf=int(g.max()+1))
            out[tag+"."+label]=row
            tests.append(row["ordinary"])
    p.st.correct(tests,"holm")
    return out


def windows(r,h):
    m=h.days.ge(3).to_numpy()
    z=p.io.dosage(r.a.raw[r.sel][m,3])
    d=r.d[m]
    g=p.groups(r.g[m])
    x=p.io.dosage(h.loc[m].fiber.to_numpy(float))
    pair=p.scaled(r.y[m])
    scores=[]
    rows=[]
    out={}
    for k,y in p.series(pair).items():
        c=p.precov(r.c[m],d,pair,k)
        a,u,s=st.single(c,x,d,z,y,g)
        scores.append(s)
        rows.append(a["gap"])
        out[k]=a
    st.signs(rows,scores)
    return out


def main():
    p.prepare()
    p.result("pe_sources")
    p.result("pe_cooked")
    r=p.cohort()
    q=daily(r.t,p.co.AWAY)
    v=means(r.t,q)
    main=windows(r,v)
    check(np.isclose(main["change"]["gap"]["beta"],
        p.result("pe_sources")["specific"]["veg.triad"]["source"]["beta"]),"source replay")
    for k,w in main.items():
        a=w["gap"]
        print("DATE",k,p.nums(w["stable"]["beta"],w["changed"]["beta"],a["beta"],*a["ci"],a["p"],a["sign"],a["maxp"],a["holm"]))
    rows=compare(r,v)
    for k,x in rows.items():
        print("PAIR",k,x["n"],p.nums(x["r"],x["rho"],x["r_product"]))
        for t in ("change","conditioned"):
            h=x[t]
            print("JOINT",k,t,p.nums(*[h[i][j] for i in ("diary","other","contrast","own","alt","unique")
                              for j in ("beta","p")],h["contrast"]["holm"],h["own"]["holm"]))
    controls=stress(r,q)
    for k,w in controls.items():
        h=w["ordinary"]
        print("CTRL",k,w["n"],p.nums(h["beta"],h["p"],h["holm"],w["huber"],w["low"],w["high"],w["largest"]))
    p.write(__file__,dict(main=main,controls=controls,rows=rows),["pe_sources","pe_cooked"])


if __name__=="__main__":
    main()
