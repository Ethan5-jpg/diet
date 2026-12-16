"""Out-of-family nonlinear adjustment in the matched and paired samples.

Use separate partial-linear slopes. For the first slope predict fiber and
the stool score from covariates. For the second, predict the score and
outcomes from covariates AND fiber. Average predictions over prespecified
family partitions before fitting the two residual slopes. The product is a
sensitivity diagnostic and need not decompose a total coefficient. Cluster
errors condition on the microbial and outcome definitions.
    python -B profiles/fiber_nonlinear.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_constraints as q
import fiber_forward as f
import numpy as np
import pandas as pd
from inventory import WORK, check, sha, write
from paths import clipped, zscore, orthogonal, adjusted, family_test, many
from flexible import residuals

OUT=WORK/"fiber_nonlinear"
SEEDS=(54812,54813,54814,54815,54816)
METHODS=("spline","boost","blend")
PANELS=("extended","stool_full","stool_past_dxa","stool_change","diary_past_dxa")


def score(first,second,g):
    """Two residual projections. Use family influence functions on fixed scales."""
    nf=int(g.max())+1
    x,m=(first-first.mean(0)).T
    t=second-second.mean(0)
    z,y=t[:,0],t[:,1:]
    xx,zz=x@x,z@z
    check(min(xx,zz)>1.e-8,"low support")
    a=x@m/xx
    b=z@y/zz
    pa,_,u=family_test(a,(x*(m-x*a)/xx)[:,None],g,nf,2)
    pb,_,v=family_test(b,(y-z[:,None]*b)*(z/zz)[:,None],g,nf,2)
    return a,b,a*b,np.maximum(pa[0],pb),np.linalg.norm(u*b+v*a,axis=0)


def estimate(c,x,m,y,g,labels,seeds=SEEDS):
    n=len(x)
    levels=int(g.max())+1
    check(levels>=100 and y.shape==(n,len(labels)),"family support")
    p=np.column_stack([x,m])
    post=np.column_stack([m,y])
    cx=np.column_stack([c,x])
    design=orthogonal(np.column_stack([np.ones(n),c]))
    design2=orthogonal(np.column_stack([np.ones(n),cx]))
    ref=score(p-design@(design.T@p),post-design2@(design2.T@post),g)
    fixed=many(design,x,m,y,g)
    check(np.allclose(fixed["ab"],ref[2]),"linear reference")
    first={k:[] for k in METHODS}
    second={k:[] for k in METHODS}
    for seed in seeds:
        a=residuals(c,p,g,seed)
        b=residuals(cx,post,g,seed)
        for k in METHODS:
            first[k].append(a[k])
            second[k].append(b[k])
    results={}
    for k in METHODS:
        r,scores=np.stack(first[k]),np.stack(second[k])
        fit=score(r.mean(0),scores.mean(0),g)
        a,b,ab,test,se=fit
        check(np.isfinite(ab).all(),"estimation")
        spread=np.stack([score(v,w,g)[2] for v,w in zip(r,scores,strict=True)])
        rows={}
        for i,key in enumerate(labels):
            rows[key]=dict(a=float(a),b=float(b[i]),ab=float(ab[i]),p=float(test[i]),se=float(se[i]),
                           linear=float(ref[2][i]),min=float(spread[:,i].min()),max=float(spread[:,i].max()))
        results[k]=rows
    return dict(n=n,nf=levels,models=results)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=q.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(q.__file__)),"assessment jobs")
    args=f.input_data()[:5]
    jobs,x,g,spec=q.assessments(*args)
    m=args[0].loc[args[3],"m_fwd"].to_numpy(float)
    results={}
    for name in PANELS:
        lookup,c,y,labels=jobs[name]
        idx=np.flatnonzero(lookup>=0)
        j=lookup[idx]
        groups=pd.factorize(g[idx])[0]
        xx,mm=zscore(clipped(np.column_stack([x[idx],m[idx]]))).T
        results[name]=estimate(c[j],xx,mm,y[j],groups,labels)
        print("FITTED",name,len(idx))
    tests=[v for tab in results.values() for method in tab["models"].values() for v in method.values()]
    for v,h in zip(tests,adjusted([w["p"] for w in tests]),strict=True):
        v["holm"]=float(h)
    for name,row in results.items():
        for method,tab in row["models"].items():
            for k,r in tab.items():
                print(name,method,k,"%+.4f => %+.4f [%.4f,%.4f] H %.3g"%
                      (r["linear"],r["ab"],r["min"],r["max"],r["holm"]))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),profiles=spec,seeds=SEEDS,
                    planned=len(tests),panels=results))
    print("NONLINEAR VERIFIED",sha(dest))


if __name__=="__main__":
    main()
