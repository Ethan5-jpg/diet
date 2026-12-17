"""Break down the frozen grain-for-vegetable contrast into five food groups.

The family-disjoint sets are time-ordered for food and stool only. The
last set contributes follow-up food and stool, never a prospective serum
outcome here. Pool all five substitutions and test direct differences.
"""
import gbase as g
import gfood as food
import gsplit as s
from gbase import p,check
import numpy as np

NAMES=tuple(g.OFFICIAL)


def main():
    g.prepare()
    data=g.result("grain_map")
    prior=p.result("pe_common_sources")["results"]["scaled"]["values"]
    samples={}
    meta={}
    seen=set()
    for tag,t,d,when,family,raw in g.panel.panels(p.cohort()):
        check(not (seen&set(family)),"disjoint")
        seen.update(family)
        c,gid,old,m,info=g.panel.build(t,d,when,family,raw)
        ev=food.read_events(t,d)
        x,_=s.matrix(t,d,ev,NAMES)
        check(np.allclose(s.pooled(x),old),"broad diary groups")
        group={}
        meta[tag]=dict(**info,support={key:g.count(x[:,i+1]>0) for i,key in enumerate(NAMES)})
        print("PANEL",tag,meta[tag],flush=True)
        for j,name,slot in [(2,"E","rectale"),(1,"B","adolescentis")]:
            z=s.estimates(c,gid,x,p.io.dosage(m[:,j]),NAMES)
            a=prior[tag]["grain.veg."+slot]
            check(all(np.isclose(z["broad"][k],a[k]) for k in ("beta","se","p")),"old slope")
            group[name]=z
        samples[tag]=group
    check(sum(z["n"] for z in meta.values())==data["n"],"same sample")
    items=list(samples.values())
    parts=s.contributions(items,NAMES)
    summary={}
    for field in ("swap","difference"):
        summary[field]=s.combine(items,field)
        for key,row in summary[field].items():
            k,name=key.split(".")
            w=row["pool"]
            if field=="swap" or w["p"]<.1:
                print(field,key,g.show(*[v[name][field][k]["beta"] for v in items],
                      w["beta"],*w["ci"],w["p"],w["holm"],row["second"]["holm"],
                      row["heterogeneity"]["p"],parts[name]["parts"].get(k,0)))
    for key,v in parts.items():
        print("PART",key,g.show(v["overall"],*v["parts"].values()))
    eq=[z["equal"] for row in items for z in row.values()]
    p.st.correct(eq,"holm")
    print("SAME",g.show(*[w["p"] for w in eq]))
    g.write(__file__,dict(meta=meta,samples=samples,parts=parts,summary=summary),["grain_map"])


if __name__=="__main__":
    main()
