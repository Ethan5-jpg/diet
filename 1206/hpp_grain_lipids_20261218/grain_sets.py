"""Dense lipidomic tests and multiplicity across survey and calibrated screens.

Do not combine first-stage estimates with coefficients in a selected subset
of species. Instead test for any second-stage signal in the entire set.
For a joint pathway screen, take the larger p-value from a fixed first
stage and the set score test. A set result has no single effect direction.
"""
import gbase as g
import gsets as b
import gassay as u
import gproxy as z
import gserum as a
import grain_calibrated as cal
import grain_influence as ref
from gbase import check
import numpy as np


def assess(rows,prior,paired):
    tests={}
    for field in ("all","by_class"):
        selected={k:v for k,v in rows.items() if k.endswith("|all")== (field=="all")}
        for k,r in selected.items():
            key,j,_=k.split("|")
            r["paired"]=dict(p=max(paired[key][j]["p"],r["p"]))
            if key in a.KEYS:
                r["donor"]=dict(p=max(prior["first"][key+"."+j]["p"],r["p"]))
        for tag in ("score","paired","donor"):
            vals=[(k,r if tag=="score" else r[tag]) for k,r in selected.items() if tag=="score" or tag in r]
            stats=a.correct([w for _,w in vals])
            tests[field+"."+tag]=stats
            print("DENSE",field,tag,stats)
            for k,r in sorted(vals,key=lambda x:x[1]["p"])[:3]:
                print("SET",k,selected[k]["n"],g.show(selected[k]["stat"],r["p"],r["q"],r["holm"]))
    return tests


def main():
    g.prepare()
    prior=g.result("grain_validate")
    raw=g.result("grain_assay")["strict"]["screen"]
    proxy=g.result("grain_calibrated")
    original=g.result("grain_serum")
    anchor=g.result("grain_raw_influence")["results"]["component"]
    v=a.inputs()
    t,q,h,c,obs=z.donor()
    check(not set(t[g.FAM])&set(v["family"]),"no overlap")
    v["x"]=v["x"].join(cal.learn(q,h,obs,v["t"],prior["info"]))
    paired={k:r["a"] for k,r in original["first"].items()}
    paired.update(proxy["first"])
    ys=u.stored(v,u.fields())[0]
    names=list(raw["rows"])+list(proxy["grid"]["stored"]["rows"])
    out={}
    for inter,name in ((False,"slope"),(True,"interaction")):
        print("BEGIN",name,len(names),flush=True)
        s,labels=b.score_table(v,ys,names,inter)
        rows,ps,target,high=b.permutation(s,labels,ref.DRAWS,ref.SEED)
        tests=assess(rows,prior,paired)
        singles={k:dict(p=float(q),z2=float(t),max_native=float(r))
                 for k,q,t,r in zip(labels,ps,target,b.tail(high,target))}
        if inter:
            check(all(np.isclose(singles[k]["p"],v0["score"]) for k,v0 in anchor.items()),"sign draw identity")
            # Extend the same maximum to transformed molecules and lipid classes.
            for grid,source,keys in (("recipe",v["molecules"],list(original["molecules"]["rows"])),
                   ("classes",v["classes"],list(original["classes"]["rows"])+list(proxy["grid"]["class"]["rows"]))):
                w,codes=b.score_table(v,source,keys,True)
                _,p1,z1,h1=b.permutation(w,codes,ref.DRAWS,ref.SEED)
                high=np.maximum(high,h1)
                singles.update({grid+"|"+k:dict(p=float(q),z2=float(t)) for k,q,t in zip(codes,p1,z1)})
            bounds=b.tail(high,np.array([v0["z2"] for v0 in singles.values()]))
            for r,pval in zip(singles.values(),bounds):
                r["maximum"]=float(pval)
        print("MAXIMUM",name,len(singles),sum(t.get("maximum",t.get("max_native"))<.05 for t in singles.values()))
        for k,t in sorted(singles.items(),key=lambda w:-w[1]["z2"])[:6]:
            print("TOP",name,k,g.show(t["p"],t.get("max_native",1.),t.get("maximum",1.)))
        out[name]=dict(rows=rows,singles=singles,tests=tests)
    g.write(__file__,dict(results=out,seed=ref.SEED,draws=ref.DRAWS),
            ["grain_validate","grain_assay","grain_calibrated","grain_serum","grain_raw_influence"])


if __name__=="__main__":
    main()
