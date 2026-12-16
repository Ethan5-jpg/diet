"""Pre-exposure timing diagnostic on a common serum, CGM and DXA panel.

Split serum draws by the first diary day, with ties in their own group.
Earlier assays cannot be downstream of the measured diary or stool. Compare
effect magnitudes on fixed pooled scales with shared-family derivatives.
The directions are trained in independent families, with different physical
and temporal meanings. There is no assertion of a common biological scale.
    python -B profiles/fiber_preexposure.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_anchor as a
import fiber_brackets as b
import fiber_coverage as co
import fiber_forward as f
import fiber_partition as p
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from paths import clipped, zscore, adjusted, many, orthogonal

OUT=WORK/"fiber_preexposure"
Y=("serum","cgm","ratio","tissue")
PAIRS=((0,1),(0,2),(2,1),(2,3))
GROUPS=("all","before","same","during_or_later")
MODELS=("core","full")


def strata(day,first):
    check(day.notna().all() and first.notna().all(),"complete sample dates")
    parts=(day.lt(first),day.eq(first),day.gt(first))
    check(np.all(np.sum(parts,axis=0)==1),"calendar partition")
    return dict(zip(GROUPS,(first.notna(),*parts),strict=True))


def fit(c,x,m,y,g,levels):
    h=co.effects(c,x,m,y,g,levels)
    a,beta,u,v,prob=h
    ab=a*beta
    lin=u*beta+v*a
    r=many(orthogonal(c),x,m,y,pd.factorize(g)[0])
    paths={}
    for j,k in enumerate(Y):
        paths[k]=dict(a=float(a[j]),b=float(beta[j]),ab=float(ab[j]),p=float(prob[j]),
                      se=float(np.linalg.norm(lin[:,j])),total=float(r["total"][j]),
                      direct=float(r["direct"][j]),partial_r=float(r["rho0"][j]))
    gaps={Y[i]+"_vs_"+Y[j]:b.gap(ab,lin[np.unique(g)],i,j) for i,j in PAIRS}
    return h,dict(tests=paths,gaps=gaps)


def evaluate(t,cal):
    z=cal["fatmass"].loc[t.index]
    g,units=pd.factorize(t[FAM])
    cov=a.cov_blocks(t,z,"with_cgm")
    ext=np.column_stack([cov["size"],clipped(t[p.NUT].to_numpy(float)),t[s.BEHAV+s.MED].to_numpy(float)])
    x,m=zscore(clipped(t[["fiber","m_fwd"]].to_numpy(float))).T
    dx,_=p.components(np.column_stack([cal[k].later.loc[t.index] for k in p.MEASURES]))
    y=zscore(np.column_stack([clipped(t[["score_lipid","score_cgm"]].to_numpy(float)),dx[:,2:4]]))
    pages={}
    fits={}
    for key,idx in strata(t.serum_day,t["first"]).items():
        w=t.loc[idx]
        n=int(w[FAM].nunique())
        item=pages[key]=dict(n=len(w),nf=n)
        if n<f.MIN:
            continue
        item["days"]=[float(v.dt.days.median()) for v in (
                w["first"]-w.serum_day,w.gut_date-w.serum_day,w.gut_date-w.endCGM,
                z.loc[w.index,"later_date"]-w.gut_date)]
        item["models"]={}
        for label,c in zip(MODELS,(cov["common"],ext),strict=True):
            h,r=fit(c[idx],x[idx],m[idx],y[idx],g[idx],len(units))
            fits[key,label]=h
            item["models"][label]=r
    contrasts={}
    for label in MODELS:
        if all((key,label) in fits for key in ("before","same")):
            gap,der=co.contrast(fits["before",label],fits["same",label])[0]
            contrasts[label]={k:co.precision(gap[i],der[:,i],len(units)) for i,k in enumerate(Y)}
    return pages,contrasts


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=p.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(p.__file__)),"version")
    d,cal,tr,ev,ab,_=f.input_data()
    t,meta=a.anchors(d,tr,ev,ab)
    z=cal["fatmass"].loc[t.index]
    idx=a.eligible(t,z,"with_cgm")&p.support(d,cal).loc[t.index]
    pages,diffs=evaluate(t.loc[idx],cal)
    tests=[v for row in pages.values() for model in row.get("models",{}).values()
           for group in model.values() for v in group.values()]
    tests.extend(v for table in diffs.values() for v in table.values())
    size=len(MODELS)*(len(GROUPS)*(len(Y)+len(PAIRS))+len(Y))
    for v,h in zip(tests,adjusted([w["p"] for w in tests],size=size),strict=True):
        v["holm"]=float(h)
    print("PREEXPOSURE",len(tests),size,Y,PAIRS)
    for label,r in pages.items():
        print(label,r["n"],r["nf"],r.get("days"))
        for model,tab in r.get("models",{}).items():
            print(model," ".join("%+.4f/%.3g"%(v["ab"],v["holm"]) for v in tab["tests"].values()),
                  "abs gap"," ".join("%+.4f/%.3g"%(v["delta"],v["holm"]) for v in tab["gaps"].values()))
            print("total"," ".join("%+.4f"%v["total"] for v in tab["tests"].values()),
                  "partial_r"," ".join("%+.4f"%v["partial_r"] for v in tab["tests"].values()))
    for k,row in diffs.items():
        print("before - same",k," ".join("%+.4f/%.3g"%(v["value"],v["holm"]) for v in row.values()))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),brackets=sha(Path(b.__file__)),
                    coverage=sha(Path(co.__file__)),planned=size,profiles=meta,panels=pages,difference=diffs))
    print("PREEXPOSURE VERIFIED",sha(dest))


if __name__=="__main__":
    main()
