"""Compare specific products with the residual within each diary category.

Separate families of tests for replacement of vegetables, additional fiber,
and the direct within-category difference. Reserve multiplicity slots for
low-support splits. All tests use leave-one-household-out jackknife errors.
"""
import gbase as g
import gcohort as h
import gfiner as d
import gserum as a
from gbase import p,check
import numpy as np


def main():
    g.prepare()
    old=g.result("grain_seventeen")
    rows={}
    for tag,t,gid,c,days,logs,raw,names in h.family_panels():
        check(len(t)==old["meta"][tag]["n"],"locked diaries")
        x,parts=d.detail(t,days[-1],h.load(t,days[-1]))
        y=p.io.dosage(logs[-1])
        if tag=="pair":
            x0,first=d.detail(t,days[0],h.load(t,days[0]))
            m=p.io.dosage(logs[0])
            changes={k:v-first[k] for k,v in parts.items()}
            rows["recent"]=d.estimate(np.c_[c,x0,m],gid,x,y,parts,first)
            rows["delta"]=d.estimate(c,gid,x-x0,p.io.dosage(logs[1]-logs[0]),changes)
            rows["delay"]=d.estimate(np.c_[c,m],gid,x0,y,first)
        else:
            rows[tag]=d.estimate(c,gid,x,y,parts)
        print("FINER",tag,len(t),flush=True)
    slots=2*len(rows)*sum(map(len,d.SPLITS.values()))
    families={}
    for field in ("veg","diff","add","other"):
        tests=[r[field] for vals in rows.values() for v in vals.values() for r in v["est"].values()]
        families[field]=a.correct(tests,slots)
        print("FAMILY",field,families[field],slots)
    for tag,vals in rows.items():
        for label,v in vals.items():
            for name,r in v["est"].items():
                y,z,w=r["veg"],r["diff"],r["add"]
                if min(y["q"],z["q"],w["q"])<.05 or (tag!="independent" and min(y["p"],z["p"])<.01):
                    print("SUB",tag,label,name,v["n"],v["other"],g.show(v["mean"],v["parent"],
                          y["beta"],y["p"],y["holm"],z["beta"],z["p"],z["holm"],w["beta"],w["p"],w["holm"]))
    g.write(__file__,dict(rows=rows,slots=slots,families=families),["grain_seventeen"])


if __name__=="__main__":
    main()
