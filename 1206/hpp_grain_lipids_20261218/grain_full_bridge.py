"""Reopen the entire serum screen for two-sample paths.

Use exactly the same questions, participants, units and covariates as
the candidate bridge. Household jackknife for each serum coefficient,
clustered SE for the independent first stage. Use the larger of the two
component p-values and correct across both organisms and every planned
question/lipid pair, including slots lacking support. Also combine grids.
These checks are post-screen and require first-stage transportability.
"""
import gbase as g
import gassay as u
import gbridge as d
import gserum as a
import gresample as r
from gbase import p,check
import numpy as np

FIELDS=("indirect","index")


def combine(external,paired,second):
    return dict(beta=float(external["beta"]*second["beta"]),
                paired=float(paired["beta"]*second["beta"]),p=max(external["p"],second["p"]),
                second=second)


def equations(v,source,key,y):
    c,x,m,h,ys=a.model_input(v,key,y)
    raw=v["x"][key].to_numpy(float)
    t=np.isfinite(raw)&np.isfinite(y).all(1)
    src=source["x"][key].to_numpy(float)
    ok=np.isfinite(src)
    w,q=d.common(np.c_[raw[t],v["logs"][t]],np.c_[src[ok],source["logs"][ok]],
                 np.array([key in a.QUANTITY,True,True]))
    check(np.allclose(w,np.c_[x,m]),"same units")
    ext=a.marginal(source["c"][ok],q[:,0],q[:,1:],p.groups(source["family"][ok]))
    within=a.marginal(c,x,m,h)
    z=np.c_[c,x,ys[:,0]]
    b,inf,_=r.delete(z,m,ys[:,1],h)
    mod,jk,_=r.delete(np.c_[z,m],x[:,None]*m,ys[:,1],h)
    rows={}
    for j,k in enumerate(g.SPECIES):
        rows[k]=dict(n=len(x),donors=int(ok.sum()),a=ext[k],internal=within[k],
                     indirect=combine(ext[k],within[k],p.st.interval(b[j],inf[:,j])),
                     index=combine(ext[k],within[k],p.st.interval(mod[j],jk[:,j])))
    return rows


def scan(v,donor,ys,label,prior):
    out={}
    for code,prev in prior["rows"].items():
        key,lipid=code.split("|")
        fit=equations(v,donor,key,ys[lipid])
        for k,t in fit.items():
            for field in FIELDS:
                check(np.isclose(t[field]["paired"],prev["taxa"][k][field]["beta"]),"same paired anchor")
            out[label+"|"+code+"|"+k]=t
    return out


def adjust(rows,name,slots):
    summary={}
    for field in FIELDS:
        items=[(key,r[field]) for key,r in rows.items()]
        tests=[dict(p=r["p"]) for k,r in items]
        summary[field]=a.correct(tests,slots)
        print("GRID",name,field,slots,summary[field],flush=True)
        for (k,r),test in zip(items,tests):
            r[name]=test
        for i,(k,r) in enumerate(sorted(items,key=lambda v:v[1]["p"])):
            if i<3 or r[name]["q"]<.1:
                s=rows[k]
                print("PATH",field,k,s["n"],s["donors"],g.show(s["a"]["beta"],s["a"]["p"],
                      r["second"]["beta"],r["second"]["p"],r["beta"],r["p"],r[name]["q"],r[name]["holm"]))
    return summary


def main():
    g.prepare()
    prior=g.result("grain_assay")["strict"]["screen"]
    basic=g.result("grain_serum")
    checked=g.result("grain_bridge")
    v=a.inputs()
    donor=d.donor(v)
    vals,_=u.stored(v,u.fields())
    rows={}
    tests={}
    total=0
    for name,y,w in (("stored",vals,prior),("recipe",v["molecules"],basic["molecules"]),
                     ("classes",v["classes"],basic["classes"])):
        results=scan(v,donor,y,name,w)
        slots=w["family"]*2
        tests[name]=adjust(results,"grid",slots)
        rows.update(results)
        total+=slots
    for tag,(key,lipid) in d.CASES.items():
        src="stored" if tag in ("coq","pc") else "classes" if lipid in v["classes"] else "recipe"
        for k in g.SPECIES:
            code="|".join((src,key,lipid,k))
            ref=checked[tag+".single."+key]
            for field in FIELDS:
                result=rows[code][field]
                old=ref[field][k]
                check(np.allclose([result["beta"],result["p"]],[old["value"],old["p"]]),"published subset")
    tests["all"]=adjust(rows,"combined",total)
    g.write(__file__,dict(rows=rows,tests=tests,slots=total),["grain_assay","grain_serum","grain_bridge"])


if __name__=="__main__":
    main()
