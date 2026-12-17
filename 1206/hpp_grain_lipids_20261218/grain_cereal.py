"""Residual cereal descriptors and robustness to reference and leverage.

Densities and total grams are retained in their original units. Changing
the reference or excluding the highest 1 percent is a sensitivity analysis.
Subtype inference requires observed nonzero exposure in at least 30 people.
"""
import gbase as g
import gcohort as h
import gcereal as d
import glabels as l
import gserum as a
from gbase import p,check
import numpy as np


def run(c,gid,x,y,names):
    return {name:d.effects(c,gid,x,m,names) for name,m in zip(g.SPECIES,y.T)}


def main():
    g.prepare()
    old=g.result("grain_seventeen")
    rows={}
    profile={}
    checks={}
    for tag,t,gid,c,days,logs,raw,taxa in h.family_panels():
        check(old["meta"][tag]["n"]==len(t),"same diaries")
        ev=h.load(t,days[-1])
        profile[tag]=d.summarize(t,days[-1],ev)
        print("PROFILE",tag,profile[tag],flush=True)
        x,detail=d.details(t,days[-1],ev)
        u,names=d.collapse(detail)
        y=p.io.dosage(logs[-1])
        z=c
        if tag=="pair":
            d0=days[0]
            v=h.load(t,d0)
            x0,u0=d.details(t,d0,v)
            z=np.c_[c,x0,p.io.dosage(logs[0])]
            delta=p.io.dosage(logs[1]-logs[0])
            rows["delta"]=run(c,gid,x-x0,delta,l.NAMES)
            # Same group memberships as the current visit.
            delta_x=u.copy()
            for j,k in enumerate(("veg",*names,"fruit","nuts","other")):
                col=("veg",*d.NAMES,"fruit","nuts","other")
                if k=="pooled_cereal":
                    idx=[col.index(b) for b in d.EXTRA if b not in names]
                    delta_x[:,j]-=u0[:,idx].sum(1)
                else:
                    delta_x[:,j]-=u0[:,col.index(k)]
            rows["delta_detail"]=run(c,gid,delta_x,delta,names)
        rows[tag]=run(z,gid,x,y,l.NAMES)
        rows[tag+"_detail"]=run(z,gid,u,y,names)
        for j,k in enumerate(g.SPECIES):
            name="independent" if tag=="independent" else "recent"
            prev=old["rows"][name][k]["swap"]["cereal_other"]
            check(np.isclose(prev["beta"],rows[tag][k]["cereal_other"]["veg"]["beta"]),"previous fit")
        for source in ("cereal_other","pasta","roll","flat"):
            i=l.NAMES.index(source)+1
            hi=float(np.quantile(x[:,i],.99))
            ok=x[:,i]<=hi
            w=np.eye(x.shape[1])[i]-np.eye(x.shape[1])[0]
            for key,m in zip(g.SPECIES,y.T):
                b,inf,*_=p.st.fit(z[ok],x[ok],m[ok],p.groups(gid[ok]))
                checks[tag+"."+key+"."+source]=dict(n=int(ok.sum()),**p.st.interval(b@w,inf@w))
    for field in ("veg","additional","other","grain"):
        tests=[v[field] for tag,u in rows.items() for s in u.values() for k,v in s.items()
               if field in v and (not tag.endswith("_detail") or k in (*d.EXTRA,"pooled_cereal"))]
        print("TEST",field,a.correct(tests))
    for tag,u in rows.items():
        for name,axis in u.items():
            for k,v in axis.items():
                if k in (*d.EXTRA,"pooled_cereal","cereal_other") or (
                        "holm" in v["veg"] and v.get("grain",{}).get("q",1.)<.05):
                    z=v["veg"]
                    print("VALUE",tag,name,k,g.show(z["beta"],z["p"],z["q"],z["holm"],
                          v["additional"]["beta"],v["additional"]["p"],
                          v["grain"]["p"] if "grain" in v else 1.,*v["leave"],v["max_weight"]))
    for k,v in checks.items():
        print("TRIM",k,g.show(v["beta"],v["p"]))
    g.write(__file__,dict(profile=profile,rows=rows,checks=checks),["grain_seventeen"])


if __name__=="__main__":
    main()
