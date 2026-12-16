"""Systematic single-taxon checks against tracking and held-out endpoints.

Select columns by training prevalence alone. Analyze one relative log
abundance at a time. A temporal consistency test requires concordance with
the within-person fiber link. The second stool never predicts a prior exam.
Associations of correlated log ratios are not independent mechanisms.
    python -B profiles/fiber_taxa.py
"""
import os
from pathlib import Path
import sweep as s
import fiber_constraints as q
import fiber_deltas as dx
import fiber_forward as f
import fiber_resolution as res
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from paths import adjusted, clipped, zscore, family_test, many, orthogonal
from scores import clr
from transfer import second

OUT=WORK/"fiber_taxa"
ENDPOINTS=("extended","stool_past_dxa","stool_change")
RANKS=("sgb","genus")


def associations(c,x,m,y,g):
    """Vectorize independent single-score fits, with clustered standard errors."""
    nf=int(g.max()+1)
    q0=orthogonal(c)
    data=np.column_stack([x,m,y])
    data-=q0@(q0.T@data)
    r=data[:,0]
    z=data[:,1:1+m.shape[1]]
    v=data[:,1+m.shape[1]:]
    xx=r@r
    a=(r@z)/xx
    e=z-r[:,None]*a
    ee=(e*e).sum(0)
    check(xx>1.e-7 and ee.min()>1.e-7,"insufficient variation")
    pa,_,_=family_test(a,e*(r/xx)[:,None],g,nf,q0.shape[1]+1)
    b=e.T@v/ee[:,None]
    errors=v-r[:,None]*(r@v/xx)
    pb=[]
    for k in range(v.shape[1]):
        inf=(errors[:,[k]]-e*b[:,k])*e/ee
        p,_,_=family_test(b[:,k],inf,g,nf,q0.shape[1]+2)
        pb.append(p)
    if y.shape[1]:
        p=np.maximum(pa[:,None],np.column_stack(pb))
        h=many(q0,x,m[:,0],y,g)
        check(np.allclose(h["ab"],a[0]*b[0]) and np.allclose(h["joint"],p[0]),"single fit")
    else:
        p=b.copy()
    return a,b,pa,p


def within(d,tr,ab,taxa):
    t=dx.rpt.visits(d.loc[d.r_ordered.eq(True)].copy()).dropna(subset=dx.MORE)
    v=dx.separated(d.loc[tr],t)
    check(v[FAM].nunique()>=f.MIN,"repeat coverage")
    return (ab[d.index.get_indexer(v.index)],second(v,taxa),dx.repeat_design(v)[2],
            zscore(clipped(v.d_fiber.to_numpy(float))),pd.factorize(v[FAM])[0])


def clean(v):
    return float("%.11g"%v)


def agreement(a,p,delta,dp):
    return np.where(a*delta>0,np.maximum(p,dp),1.)


def table(tr,ev,taxa,ab,rep,jobs,x,g,rank):
    def roll(z):
        return (z,taxa) if rank=="sgb" else res.collapse(z,taxa,"g")
    w,labels=roll(ab)
    support=np.mean(w[tr]>0,axis=0)
    ix=np.flatnonzero(support>=.1)
    check(len(ix)>10,"taxonomy")
    base=clr(w[ev],ix)
    past,new,c,df,units=rep
    diff=clr(roll(new)[0],ix)-clr(roll(past)[0],ix)
    delta,_,dp,_=associations(c,df,zscore(clipped(diff)),np.empty((len(df),0)),units)
    tests={labels[i]:dict(tracking=dict(a=clean(delta[j]),p=clean(dp[j]),n=len(df)))
           for j,i in enumerate(ix)}
    for group in ENDPOINTS:
        lookup,c,y,names=jobs[group]
        rows=np.flatnonzero(lookup>=0)
        j=lookup[rows]
        v=zscore(clipped(np.column_stack([x[rows],base[rows]])))
        a,b,_,p=associations(c[j],v[:,0],v[:,1:],y[j],pd.factorize(g[rows])[0])
        for col,k in enumerate(names):
            name=group+"."+k
            matched=agreement(a,p[:,col],delta,dp)
            for i,row in enumerate(tests.values()):
                row[name]=dict(a=clean(a[i]),b=clean(b[i,col]),ab=clean(a[i]*b[i,col]),
                               p=clean(p[i,col]),n=len(j))
                row["tracked."+name]=dict(p=clean(matched[i]))
    for row in tests.values():
        row["both"]=dict(p=max(row["tracked.extended."+k]["p"] for k in ("serum","ratio")))
    return tests


def adjust(tables):
    all_rows=[v for hypotheses in tables.values() for row in hypotheses.values() for v in row.values()]
    for method in ("holm","bh"):
        values=adjusted([v["p"] for v in all_rows],method=method)
        for v,value in zip(all_rows,values,strict=True):
            v[method]=clean(value)
    return len(all_rows)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=res.OUT/"estimates.json"
    other=dx.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(res.__file__)) and
          s.get(other)["code"]==sha(Path(dx.__file__)),"training source")
    d,cal,tr,ev,ab,_=f.input_data()
    _,taxa=s.abundance(d)
    jobs,x,g,meta=q.assessments(d,cal,tr,ev,ab)
    rep=within(d,tr,ab,taxa)
    tables={rank:table(tr,ev,taxa,ab,rep,jobs,x,g,rank) for rank in RANKS}
    size=adjust(tables)
    print("TAXA",size,len(rep[-1]),"holm bh best_p best_holm best_bh")
    for rank,items in tables.items():
        for name in next(iter(items.values())):
            test=[row[name] for row in items.values()]
            print(rank,name,len(test),*[sum(k[c]<.05 for k in test) for c in ("holm","bh")],
                  *(round(min(x[k] for x in test),8) for k in ("p","holm","bh")))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),deltas=sha(other),training=meta,
                    planned=size,tables=tables))
    print("TAXA VERIFIED",sha(dest))


if __name__=="__main__":
    main()
