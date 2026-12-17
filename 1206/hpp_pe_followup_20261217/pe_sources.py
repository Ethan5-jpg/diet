"""Reported food pattern and observed sources of fiber in the repeat-PE sample.

Real days are equally weighted within person. Attribute dietary fiber to
recorded food categories, retain the residual and verify daily totals.
Reported baseline portions are not grams or changes from a pre-history diet.
"""
import pe_core as p
import pe_stats as st
import pe_history as hist
import pe_records as rec
import numpy as np
import pandas as pd
from inventory import PID,DAY,check

GROUPS={
  "veg":["Vegetables"],
  "fruit":["Fruits"],
  "pulse":["Pulses and products"],
  "nuts":["Nuts, seeds, and products"],
  "whole":["Bread_wholewheat","Pasta, Grains and Side dishes_wholewheat"],
  "bread":["Bread"],
  "grains":["Pasta, Grains and Side dishes","Cereals"],
  "sweet":["Sweets","baked goods","sweet milk products","Snacks"],
  "preserved":["Canned veg and fruits"],
}
ENERGY={
  "red_processed":["Beef, veal, lamb, and other meat products","Processed meat products"],
  "fish":["Fish and seafood"],"dairy":["milk, cream cheese and yogurts","Hard cheese","sweet milk products"],
  "poultry":["Poultry and its products"],"oils":["Med Oil and fats","Oils and fats"],
  "drinks":["Drinks","fruit juices and drinks","Alcoholic Drinks"],
}


def categorize(v,mapping):
    lookup={k:tag for tag,keys in mapping.items() for k in keys}
    check(len(lookup)==sum(map(len,mapping.values())),"disjoint categories")
    return v.map(lookup).fillna("remaining")


def source_table(t,days,event):
    check(not days.duplicated(DAY).any(),"day keys")
    idx=days.set_index(DAY)
    out=pd.DataFrame(index=t.index)
    for col,groups in (("fiber",GROUPS),("kcal",ENERGY)):
        label=categorize(event.category,groups)
        z=event.groupby(DAY+[label.rename("group")])[col].sum().unstack(fill_value=0.)
        z=z.reindex(index=idx.index,columns=[*groups,"remaining"],fill_value=0.)
        ref=idx.fiber_g if col=="fiber" else idx.energy_kcal
        check(np.allclose(z.sum(1),ref),"category totals")
        scale=1000. if col=="fiber" else 100.
        table=z.div(idx.energy_kcal,axis=0)*scale
        if col=="fiber":
            # Sum first. A zero category on a valid day is an observed zero.
            table["plant4"]=table[["veg","fruit","pulse","nuts"]].sum(1)
        out=out.join(table.groupby(level=PID).mean().add_prefix(col+"_"))
    for k in rec.MACRO:
        grams=event.groupby(DAY)[k].agg(["sum","count","size"]).reindex(idx.index)
        use=grams["count"].eq(grams["size"])
        val=(1000.*grams["sum"]/idx.energy_kcal).where(use)
        out[k]=val.groupby(level=PID).mean().where(val.groupby(level=PID).count().ge(3))
    return out


def real(t,q,summary):
    ok=summary.density.notna()
    t=t.loc[ok]
    v=q.loc[q.research_stage.eq(p.co.AWAY)&q[PID].isin(t.index)]
    event=rec.events(t,v)
    compare=source_table(t,v,event)
    compare=compare.join(summary[["days","grams","kcal","density","ratio"]])
    fields=["fiber_"+k for k in [*GROUPS,"remaining"]]
    check(np.allclose(compare[fields].sum(1),compare.density),"equal-day weighting")
    return compare


def linked(r,table,ok):
    t=r.t.loc[ok]
    g=p.groups(r.g[ok])
    d=r.d[ok]
    pair=p.scaled(r.y[ok])
    y=p.series(pair)["change"]
    z0=p.io.dosage(r.a.raw[r.sel][ok,3])
    ze=p.io.dosage(np.log1p(r.raw[r.sel][ok,2]/.0001))
    tests=[]
    data={}
    for name in ["veg","fruit","pulse","nuts","whole","bread","grains","sweet","preserved","plant4"]:
        food=table["fiber_"+name].to_numpy(float)
        if min(((food>0)&(d==i)).sum() for i in (0.,1.))<10:
            continue
        for m,z in (("triad",z0),("rectale",ze)):
            alt=table.density.to_numpy(float)-food
            item={}
            for k,x in (("source",food),("without",alt)):
                res=st.single(r.c[ok],p.io.dosage(x),d,z,y,g)[0]["gap"]
                tests.append(res)
                item[k]=res
            data[name+"."+m]=item
    p.st.correct(tests,"holm",size=40)
    return data


def main():
    p.prepare()
    ref=p.result("pe_records")
    check(ref["event_hash"]==p.sha(rec.EVENT),"event source")
    r=p.cohort()
    q=rec.da.daily(r.t)
    v=rec.summaries(r.t,q)
    ok=v.density.notna().to_numpy()
    d=r.d[ok]
    c=np.c_[np.ones(len(d)),r.controls["basic"][ok,1],r.controls["basic"][ok,3]]
    t=real(r.t,q,v)
    desc=hist.describe(t,c,d,r.g[ok])
    early=hist.describe(hist.dietary(r.t).loc[ok],c,d,r.g[ok])
    y=linked(r,t,ok)
    for name,rows in (("FOOD",desc),("MATCH",early)):
        for k,h in rows.items():
            print(name,k,*h["n"],p.nums(*h["raw"],h["beta"],h["p"],h["holm"]))
    for k,h in y.items():
        print("COMP",k,p.nums(*[s[w] for s in h.values() for w in ("beta","p","holm")]))
    p.write(__file__,dict(real=desc,matched=early,specific=y),["pe_records"])


if __name__=="__main__":
    main()
