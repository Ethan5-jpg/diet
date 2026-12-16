"""Matched oral and gut projections for genuinely later DXA exams.

Train both microbial directions on the same non-following families and
measure parallel associations with diversity on the same subjects. Require
an entire diary before both samples and the DXA after both, with delay
sensitivity and no clinical inference about either microbiome compartment.
    python -B profiles/fiber_sites.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_partition as p
import fiber_forward as f
import numpy as np
import pandas as pd
from features import load
from scores import confounders, train_score, apply_score
from inventory import FAM, WORK, check, sha, write
from paths import clipped, zscore, orthogonal, family_test, many, adjusted
from scipy.stats import t as student

OUT=WORK/"fiber_sites"
M=("gut_score","oral_score","gut_shannon","oral_shannon")
OUTCOMES=("log_ratio","log_size","pctfat")
TIMES=("ordered","within14","paired")
MODELS=("common","full","pre_dxa")
EXTRA=("gut_vs_oral","gut_vs_diversity")


def valid(d):
    return (d.oral_observed.eq(True)&d["last"].lt(d.oral_date)&d["last"].lt(d.gut_date)
            &d.gut_shannon.notna()&d.oral_shannon.notna())


def fit_scores(d,ab,tr,ev):
    use=tr&valid(d)
    new=ev&valid(d)
    t=d.loc[use]
    check(t[FAM].nunique()>=200 and not set(t[FAM])&set(d.loc[new,FAM]),"family overlap")
    with load("oral.npz") as src:
        i=pd.Index(src["pid"]).get_indexer(d.index)
        check((i>=0).all(),"oral alignment")
        oral=src["ab"][i]
    c=confounders(t,np.ones(len(t),bool))
    x=t.fiber.to_numpy(float)
    out=d.copy()
    meta=dict(training=len(t),families=int(t[FAM].nunique()))
    for key,z in zip(M[:2],(ab,oral),strict=True):
        sel=z[use|new]
        check(np.isfinite(sel).all() and np.allclose(sel.sum(axis=1),1,atol=.001),"composition")
        model=train_score(z[use],x,c)
        out[key]=np.nan
        out.loc[new,key]=apply_score(z[new],model)
        meta[key]=len(model["sel"])
    return out,meta


def parallel(c,x,m,y,g):
    """Conditional b for each mediator. Compute family influences for the parallel products."""
    n,p=m.shape
    q=orthogonal(c)
    nf=int(g.max()+1)
    v=np.column_stack([x,m,y])
    v-=q@(q.T@v)
    x,m,y=v[:,0],v[:,1:p+1],v[:,p+1:]
    xx=x@x
    a=x@m/xx
    u=m-x[:,None]*a
    total=x@y/xx
    shape=u.T@u
    check(np.linalg.cond(shape)<1.e6,"singular mediator block")
    inv=np.linalg.inv(shape)
    b=inv@(u.T@y)
    err=y-x[:,None]*total-u@b
    ab=a[:,None]*b
    direct=np.linalg.lstsq(v[:,:p+1],y,rcond=None)[0][0]
    check(np.allclose(ab.sum(0),total-direct),"parallel identity")
    pa,_,ua=family_test(a,x[:,None]*u/xx,g,nf,q.shape[1]+1)
    block=[]
    derivatives=[]
    for j in range(p):
        pb,_,ub=family_test(b[j],err*(u@inv[:,j])[:,None],g,nf,q.shape[1]+p+1)
        derivatives.append(ua[:,[j]]*b[j]+ub*a[j])
        block.append(np.maximum(pa[j],pb))
    return a,b,ab,np.stack(block),np.stack(derivatives),direct,total


def evaluate(d,cal,when):
    ref="stool" if when=="paired" else ""
    z=cal["fatmass"]
    ok=p.support(d,cal,ref)&d[list(M)].notna().all(1)
    ok &= (z.later_date-d.oral_date).dt.days.between(90,1095)
    if ref:
        ok &= z.stool_date.lt(d.oral_date)
    if when=="within14":
        ok &= (d.gut_date-d.oral_date).dt.days.abs().le(14)
    t=d.loc[ok]
    g,fam=pd.factorize(t[FAM])
    out=dict(n=len(t),nf=len(fam))
    if len(fam)<f.MIN:
        return out
    x,*_=zscore(clipped(t[["fiber"]].to_numpy(float))).T
    m=zscore(clipped(t[list(M)].to_numpy(float)))
    raw,units,_=p.inputs(t,cal,ref)
    labels=("common","full","past_dxa") if ref else ("common","full")
    table={}
    for key,model in zip(MODELS[:len(labels)],labels,strict=True):
        c,v=raw[model]
        c=np.column_stack([c,(t.oral_date-t["last"]).dt.days/30])
        y=(v/units)[:,[p.Y.index(k) for k in OUTCOMES]]
        a,b,ab,tests,inf,direct,total=parallel(c,x,m,y,g)
        single=many(orthogonal(c),x,m[:,0],y,g)
        records={}
        for i,trait in enumerate(OUTCOMES):
            rows={}
            for j,lab in enumerate(M):
                rows[lab]=dict(a=float(a[j]),b=float(b[j,i]),value=float(ab[j,i]),
                               se=float(np.linalg.norm(inf[j,:,i])),p=float(tests[j,i]))
            for j,lab in enumerate(EXTRA,start=1):
                gap=float(ab[0,i]-ab[j,i])
                se=float(np.linalg.norm(inf[0,:,i]-inf[j,:,i]))
                rows[lab]=dict(value=gap,se=se,p=float(2*student.sf(abs(gap)/se,len(fam)-1)))
            records[trait]=dict(gut_alone=float(single["ab"][i]),direct=float(direct[i]),
                                total=float(total[i]),effects=rows)
        table[key]=records
    return dict(**out,models=table,median_lag=[float((t[k]-t["last"]).dt.days.median())
                for k in ("gut_date","oral_date")])


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=p.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(p.__file__)),"DXA version")
    d,cal,tr,ev,ab,_=f.input_data()
    t,meta=fit_scores(d,ab,tr,ev)
    rows={k:evaluate(t,cal,k) for k in TIMES}
    tests=[v for period in rows.values() for model in period.get("models",{}).values()
           for outcome in model.values() for v in outcome["effects"].values()]
    size=(2*len(TIMES)+1)*len(OUTCOMES)*(len(M)+len(EXTRA))
    for v,h in zip(tests,adjusted([v["p"] for v in tests],size=size),strict=True):
        v["holm"]=float(h)
    print("TRAINING",meta,"planned",size,"fit",len(tests))
    for k,r in rows.items():
        print(k,r["n"],r["nf"],r.get("median_lag"))
        for method,table in r.get("models",{}).items():
            for outcome,stats in table.items():
                print(k,method,outcome,"%.4f"%stats["gut_alone"],
                      " ".join("%+.4f/%.3g"%(v["value"],v["holm"]) for v in stats["effects"].values()))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),training=meta,planned=size,panels=rows))
    print("SITES VERIFIED",sha(dest))


if __name__=="__main__":
    main()
