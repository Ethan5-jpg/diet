"""Do the three species respond differently to a source contrast?

Pair the family influences of the standardized outcomes before testing
species differences. Repeat with measured g/day, usable substitution ranges
and self-reported history. Use the same control list as pe_common_sources.
Each common estimate summarizes the same model in disjoint sets, not a
causal effect or an individual dietary recommendation.
"""
import pe_core as p
import pe_common_sources as src
import pe_sources as food
import pe_records as rec
import numpy as np
from inventory import PID,DAY,check

LABELS=("R","B","E","T")
DIFF=((2,0),(2,1),(1,0))


def gram(t,days):
    e=rec.events(t,days)
    tag=food.categorize(e.category,food.GROUPS)
    q=e.groupby(DAY+[tag.rename("group")]).fiber.sum().unstack(fill_value=0.)
    day=days.set_index(DAY)
    x=q.reindex(index=day.index,columns=[*food.GROUPS,"remaining"],fill_value=0.)
    check(np.allclose(x.sum(1),day.fiber_g),"absolute grams")
    u=x.groupby(level=PID).mean().reindex(t.index)
    return np.c_[u.veg,u.whole+u.bread+u.grains,u.fruit,u.nuts+u.pulse,u.remaining+u.sweet+u.preserved]


def history(tag,t):
    if tag=="repeat":
        v=p.co.survey(t)
        ok,_,d=src.g.ln.history(t,v)
        check(ok.sum()==616,"baseline questionnaire")
    else:
        ok=np.ones(len(t),bool)
        check(t[p.co.STABLE].isin([0,1,2]).all(),"recorded change")
        d=t[p.co.STABLE].ne(0).to_numpy(float)
    return ok,d


def contrasts(c,x,m,g,d=None):
    k=x.shape[1]
    direction=np.eye(k)[1]-np.eye(k)[0]
    if d is None:
        items={"all":direction}
        terms=x
    else:
        c=np.c_[c,d]
        terms=np.c_[x,x*d[:,None]]
        zero=np.zeros(k)
        items=dict(no=np.r_[direction,zero],yes=np.r_[direction,direction],
                   gap=np.r_[zero,direction])
    estimates=[p.st.fit(c,terms,y,p.groups(g))[:2] for y in m.T]
    results={}
    for key,vector in items.items():
        point=[v@vector for v,_ in estimates]
        influence=[u@vector for _,u in estimates]
        values={name:p.st.interval(a,b) for name,a,b in zip(LABELS,point,influence,strict=True)}
        for a,b in DIFF:
            adj=p.st.interval(point[a]-point[b],influence[a]-influence[b])
            values[LABELS[a]+"_"+LABELS[b]]=adj
        results[key]=values
    return results


def analyze(c,g,x,m,raw,diet,ok,d):
    y=p.io.dosage(m)
    keep=(x[:,0]>=1.)&(x[:,1]>=1.)
    data=dict(density=contrasts(c,x,y,g)["all"],grams=contrasts(c,diet,y,g)["all"])
    if keep.sum()>=35:
        data["overlap"]=contrasts(c[keep],x[keep],y[keep],g[keep])["all"]
    a,b=p.io.dosage(np.c_[raw,raw.sum(1)]),p.io.dosage(np.log1p(np.c_[raw,raw.sum(1)]/.00001))
    for k,q in (("relative",a),("offset",b)):
        data[k]=contrasts(c,x,q,g)["all"]
    u=contrasts(c[ok],x[ok],y[ok],g[ok],d[ok])
    data.update(u)
    return data,dict(n=len(g),overlap=int(keep.sum()),history=int(ok.sum()),yes=int(d[ok].sum()))


def main():
    p.prepare()
    old=p.result("pe_common_sources")["results"]["scaled"]["values"]
    h={}
    meta={}
    for tag,t,days,stool,family,raw in src.panels(p.cohort()):
        c,g,x,m,info=src.build(t,days,stool,family,raw)
        ok,d=history(tag,t)
        rows,meta[tag]=analyze(c,g,x,m,raw,gram(t,days),ok,d)
        for short,name in zip(LABELS,src.AXES,strict=True):
            recorded=old[tag]["grain.veg."+name]["beta"]
            check(np.isclose(rows["density"][short]["beta"],recorded),"same contrasts")
        print("META",tag,meta[tag],flush=True)
        h[tag]=rows
    common=sorted(set.intersection(*[set(q) for q in h.values()]))
    tables=[{k+"."+name:w for k in common for name,w in table[k].items()} for table in h.values()]
    combined=src.combine(tables)
    print("FAMILY",len(combined),*[sum(v[k]["holm"]<.05 for v in combined.values())
            for k in ("pool","second","third","heterogeneity")])
    for key,v in combined.items():
        a=v["pool"]
        if key.startswith(("density.","grams.","gap.")) or key.endswith((".E",".B",".T")):
            values=[b[key]["beta"] for b in tables]
            print("CHECK",key,p.nums(*values,a["beta"],*a["ci"]),
                  *[format(w,".5g") for w in (a["p"],a["holm"],v["second"]["holm"],v["heterogeneity"]["holm"])])
    p.write(__file__,dict(sets=h,meta=meta,results=combined),["pe_common_sources"])


if __name__=="__main__":
    main()
