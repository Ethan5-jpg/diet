"""Multivariate prospective association without the supervised serum direction.

Within each species require both draws. For the mediator-outcome path test
an omnibus sum of squared cluster scores and their maximum. Reuse one wild
sign per family across the full panel so assay correlations persist. The
first path is estimated without conditioning on a post-question blood draw.
The joint test asks whether both the exposure-mediator link and at least one
conditional serum association exist. It does not estimate a causal pathway.
    python -B profiles/serum_omnibus.py
"""
import os
from pathlib import Path
import sweep as s
import serum_forward as m
import serum_sensitivity as a
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, write, sha
from paths import adjusted, clipped, zscore, orthogonal, family_test

OUT=WORK/"serum_omnibus"
DRAWS=19999
SEED=829711
TIMES=("prior","follow","conditional","change")


def residual(c,v):
    q=orthogonal(c)
    return v-q@(q.T@v)


def first(c,x,u,g):
    q=orthogonal(c)
    rx,ru=residual(q,np.column_stack([x,u])).T
    alpha=rx@ru/(rx@rx)
    influence=(ru-rx*alpha)*rx/(rx@rx)
    p,_,_=family_test(alpha,influence[:,None],g,int(g.max()+1),q.shape[1]+1)
    return dict(a=float(alpha),pa=float(p[0]))


def score(c,u,y,g,groups):
    # Restricted residuals under the null. One sign for all records in a family.
    a,b=residual(c,np.column_stack([u,y])).T
    z=np.bincount(g,weights=a*b,minlength=groups)
    n=np.linalg.norm(z)
    return None if n<1.e-11 else z/n


def columns(c,x,u,values,g):
    out={k:[] for k in TIMES}
    names=[]
    groups=int(g.max()+1)
    counts=[]
    for k,pair in values.items():
        take=np.isfinite(pair).all(axis=1)
        if len(np.unique(g[take]))<m.MIN:
            continue
        z=pair[take]
        y=np.clip(z,*np.quantile(z,[.01,.99]))
        h=np.column_stack([c[take],x[take]])
        terms=[y[:,0],y[:,1],y[:,1],y[:,1]-y[:,0]]
        block={}
        for key,a in zip(TIMES,terms,strict=True):
            design=np.column_stack([h,y[:,0]]) if key=="conditional" else h
            block[key]=score(design,u[take],a,g[take],groups)
        if any(v is None for v in block.values()):
            continue
        for key in TIMES:
            out[key].append(block[key])
        names.append(k)
        counts.append(int(take.sum()))
    check(names,"no usable species")
    return {k:np.column_stack(v) for k,v in out.items()},names,counts


def tests(values,signs,pa,names):
    sample=(values.sum(axis=0))**2
    boot=(signs@values)**2
    total=float(sample.sum())
    highest=float(sample.max())
    p1=(1+np.sum(boot.sum(axis=1)>=total-1.e-12))/(len(signs)+1.)
    p2=(1+np.sum(boot.max(axis=1)>=highest-1.e-12))/(len(signs)+1.)
    return dict(n=len(names),largest=names[int(np.argmax(sample))],sum=total,maximum=highest,
                p_sum=float(p1),p_max=float(p2),joint_sum=float(max(pa,p1)),joint_max=float(max(pa,p2)))


def run(t,waves,draws=DRAWS):
    z=a.designs(t)
    g,fam=pd.factorize(t[FAM])
    x,u=zscore(clipped(t[["x_predicted","micro"]].to_numpy(float))).T
    values={k:np.column_stack([v[k] for v in waves]) for k in waves[0]}
    signs=np.random.default_rng(SEED).integers(0,2,size=(draws,len(fam)),dtype=np.int8)*2.-1.
    info={}
    all_terms=[]
    for model in ("basic","combined"):
        c=z[model]
        model_info=first(c,x,u,g)
        blocks,labels,n=columns(c,x,u,values,g)
        model_info.update(span=[min(n),max(n)],fields=len(labels),tests={})
        for clock,v in blocks.items():
            w=tests(v,signs,model_info["pa"],labels)
            model_info["tests"][clock]=w
            if clock!="prior":
                all_terms.extend([(w,k) for k in ("sum","max")])
        info[model]=model_info
    for (w,name),ph in zip(all_terms,adjusted([v["joint_"+k] for v,k in all_terms]),strict=True):
        w["holm_"+name]=float(ph)
    return info


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=m.OUT/"estimates.json"
    t,waves,_,_=m.locked()
    v=a.enrich(t.loc[m.selected(t)]).dropna(subset=a.SIZE)
    rows=run(v,[w.loc[v.index] for w in waves])
    for model,info in rows.items():
        print("PANEL",model,len(v),info["fields"],info["span"],info["a"],info["pa"])
        for k,w in info["tests"].items():
            print(k,w["largest"],*(round(w[z],6) for z in ("sum","maximum","p_sum","p_max","joint_sum","joint_max")),
                  round(w.get("holm_sum",1.),6),round(w.get("holm_max",1.),6))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),models=rows,
                    sensitivity=sha(Path(a.__file__)),seed=SEED,draws=DRAWS))
    print("SERUM OMNIBUS VERIFIED",sha(dest))


if __name__=="__main__":
    main()
