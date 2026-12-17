"""Food portion sensitivity for named grains, both taxa and repeated diaries.

Separate per-contrast multiplicity families spanning the four time models,
two organisms and all selected foods. Trimming removes the highest five
percent of nonzero absolute doses, not the highest percent of the panel.
"""
import gbase as g
import gcohort as h
import gportions as d
import gserum as a
from gbase import p,check
import numpy as np


def main():
    g.prepare()
    old=g.result("grain_finer")
    rows={}
    for tag,t,gid,c,days,logs,raw,names in h.family_panels():
        x,w=d.portions(t,days[-1],h.load(t,days[-1]))
        y=p.io.dosage(logs[-1])
        if tag=="pair":
            x0,v=d.portions(t,days[0],h.load(t,days[0]))
            m=p.io.dosage(logs[0])
            rows["recent"]=d.panel(np.c_[c,x0,m],gid,x,w,y,v)
            rows["delta"]=d.panel(c,gid,x-x0,{k:q-v[k] for k,q in w.items()},p.io.dosage(logs[1]-logs[0]))
            rows["delay"]=d.panel(np.c_[c,m],gid,x0,v,y)
        else:
            rows[tag]=d.panel(c,gid,x,w,y)
        print("PHASE",tag,flush=True)
    for phase in ("independent","delay","delta"):
        for label,item in rows[phase].items():
            if "." not in label:
                continue
            for j in g.SPECIES:
                prev=old["rows"][phase][label]["est"][j]["add"]
                now=item["results"]["fiber"][j]
                check(np.isclose(prev["beta"],now["beta"]),"same nested coefficient")
    stats={}
    slots=2*len(rows)*len(d.CASES)
    for field in ("fiber","fixed_energy","trim","frequency","energy"):
        tests=[r["results"][field][k] for panel in rows.values() for r in panel.values()
               if field in r["results"] for k in g.SPECIES]
        stats[field]=a.correct(tests,slots)
        print("FAMILY",field,stats[field],slots)
    for name,panel in rows.items():
        for k,w in panel.items():
            z=w["results"]
            for j in g.SPECIES:
                if min(s[j]["q"] for s in z.values())<.05 or (name!="independent" and z["fiber"][j]["p"]<.01):
                    print("DOSE",name,k,j,w["n"],g.show(z["fiber"][j]["standard"],*[z[u][j][v]
                              for u in ("fiber","trim","fixed_energy","frequency","energy") if u in z
                              for v in ("beta","p")]))
    g.write(__file__,dict(rows=rows,stats=stats,slots=slots),["grain_finer"])


if __name__=="__main__":
    main()
