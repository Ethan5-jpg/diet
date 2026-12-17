"""Descriptor decomposition in repeated and disjoint baseline panels.

Use a common 17-part partition. Each unit is +1 g/1000 kcal of the indicated
source and -1 g/1000 kcal of vegetables. Report contribution to the broad
slope, low support and the largest normalized observation weight. The latter
can flag an apparently steep slope in a very sparse food category.
"""
import gbase as g
import gcohort as h
import gsplit as s
import glabels as l
import grain_change as ch
from gbase import p,check
import numpy as np


def compare(c,gid,x,m,names):
    return {k:s.estimates(c,gid,x,y,names) for k,y in zip(g.SPECIES,p.io.dosage(m).T)}


def adjust(rows):
    for v in ("swap","difference","equal"):
        allrows=[w for u in rows.values() for o in u.values() for w in
                 ([o[v]] if v=="equal" else list(o[v].values()))]
        p.st.correct(allrows,"holm")
        for w,q in zip(allrows,p.adjusted([w["p"] for w in allrows],method="bh")):
            w["q"]=float(q)
        print("FAMILY",v,len(allrows),sum(x["holm"]<.05 for x in allrows),sum(x["q"]<.05 for x in allrows))


def main():
    g.prepare()
    old=g.result("grain_change")["models"]
    rows={}
    meta={}
    names=l.NAMES
    for tag,t,gid,c,days,m,raw,taxa in h.family_panels():
        print("START",tag,len(t),gid.max()+1,flush=True)
        x=[]
        for d in days:
            ev=h.load(t,d)
            x.append(l.build(t,d,ev)[0])
        meta[tag]=dict(n=len(t),nf=int(gid.max()+1),days=len(days[-1]),
                       profile=l.profiles(t,days[-1],ev))
        if tag=="independent":
            rows[tag]=compare(c,gid,x[0],m[0],names)
            continue
        blocks=ch.models(c,gid,*x,*m,names)
        for u in g.SPECIES:
            check(np.isclose(blocks["delta"][u]["broad"]["beta"],old["delta"][u]["broad"]["beta"]),"aggregate")
        rows.update(blocks)
        # Repeat the delay test without using changes measured at follow-up.
        base=l.design(t,days[0],t.gut_date)
        gap=(t.r_gut_date-t.gut_date).dt.days.to_numpy(float)/365.25
        rows["prospective"]=compare(np.c_[base,gap,p.io.dosage(m[0])],gid,x[0],m[1],names)
    adjust(rows)
    for tag,u in rows.items():
        for name,z in u.items():
            print("GROUP",tag,name,g.show(z["broad"]["beta"],z["broad"]["p"],z["equal"]["p"],z["equal"]["holm"]))
            for k,v in z["swap"].items():
                if v["p"]<.015 or (tag=="recent" and abs(v["part"])>=.01):
                    print("ITEM",tag,name,k,g.show(v["beta"],*v["ci"],v["p"],v["q"],v["holm"],v["part"],v["maximum"]))
    for k,z in meta["independent"]["profile"].items():
        print("FOOD",k,z["n"],round(z["density"],4),
              *[u+"="+str(round(v["share"],2)) for u,v in z["tags"].items() if v["share"]>.18])
    g.write(__file__,dict(rows=rows,meta=meta),["grain_change"])


if __name__=="__main__":
    main()
