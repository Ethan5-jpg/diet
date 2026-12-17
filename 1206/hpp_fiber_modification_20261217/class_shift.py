"""Class-level coherence, broad concentration shifts and timing.

This is motivated by the molecular history screen. Freeze class membership
by the assay prefix, never by the signs of fitted effects. Use training
location, clipping and scales, matched analytes at both time points, and
at least 75% observed matched analytes per class. Compare a class to the
remainder of the profile using standardized differences, not molar ratios.
"""
import study_io as io
import panels as pa
import interaction_stats as st
import lysope_detail as ld
import lysope_specificity as lp
import history_panel as hp
import dxa_timing as dt
import serum_cohort as co
import lipid_sets
import numpy as np
import pandas as pd
from inventory import FAM,check
from collections import Counter

SEED=462112
DRAWS=19999


def averages(w,obs,idx):
    n=obs[:,idx].sum(1)
    part=(w[:,:,idx]*obs[:,None,idx]).sum(2)
    return np.where(n[:,None]>=.75*idx.sum(),part/np.maximum(1,n[:,None]),np.nan)


def panels(t,waves,recipe):
    names,limits,_,_=recipe
    v=[q.loc[t.index,names].to_numpy(float) for q in waves]
    obs=np.isfinite(v[0])&np.isfinite(v[1])
    scales=np.stack([io.s.scale_apply(u,limits)[0] for u in v],axis=1)
    labels=np.array([lipid_sets.species(k) for k in names])
    data={}
    for name,n in sorted(Counter(labels).items()):
        if n>=4:
            idx=labels==name
            y=averages(scales,obs,idx)
            data[name]=y
            data["relative_"+name]=y-averages(scales,obs,~idx)
    data["all"]=averages(scales,obs,np.ones(len(names),bool))
    data["non_tag"]=averages(scales,obs,labels!="tag")
    data["non_pe"]=averages(scales,obs,~np.isin(labels,["pe","lysope"]))
    data["relative_lysope18"]=np.where(obs[:,names.index(ld.FIELD),None],
                                         scales[:,:,names.index(ld.FIELD)]-data["non_pe"],np.nan)
    return data,dict(Counter(labels.tolist()))


def restrict(t):
    ok=t[co.STABLE].isin([0,1,2]).to_numpy(bool)
    changed=t[co.STABLE].ne(0).to_numpy(float)
    return ok,changed


def clock(c,y):
    return dict(prior=(c,y[:,0],None),follow=(c,y[:,1],None),change=(c,y[:,1]-y[:,0],None),
                conditioned=(np.c_[c,y[:,0]],y[:,1],y[:,0]))


def evaluate(a,t,traits,proxy):
    x,score,h,z=io.dosage(a.raw).T
    ok,d=restrict(t)
    rows={}
    scores=[]
    for key,pair in traits.items():
        sel=ok&np.isfinite(pair).all(1)
        g,ids=pd.factorize(a.groups[sel])
        if len(ids)<60 or min(d[sel].sum(),(1-d[sel]).sum())<30:
            continue
        mat=pair[sel]
        y=(mat-mat.mean(0))/mat[:,1].std(ddof=1)
        for model in ("basic","full"):
            c=a.controls[model][sel]
            for diet,u in (("plant",x),("extended",proxy["extended"])):
                for time,(cov,resp,early) in clock(c,y).items():
                    name=".".join((key,model,diet,time))
                    ordinary=st.product(cov,u[sel],z[sel],resp,g)
                    strata=lp.moderation(cov,u[sel],z[sel],resp,g,d[sel],early)
                    gap,contribution=hp.history(c,u[sel],z[sel],d[sel],resp,g,early)
                    check(np.isclose(gap["beta"],strata["gap"]["beta"]),"history")
                    values=np.zeros(a.nf)
                    values[ids]=contribution
                    scores.append(values)
                    rows[name]=dict(n=int(sel.sum()),nf=len(ids),ordinary=ordinary,**strata)
    w=np.column_stack(scores)
    rng=np.random.default_rng(SEED)
    reference=np.abs(w.sum(0))
    counts=np.ones(len(reference),int)
    any_max=np.ones(len(reference),int)
    for i in range(0,DRAWS,256):
        signs=2.*rng.integers(0,2,size=(min(256,DRAWS-i),len(w)),dtype=np.int8)-1.
        v=np.abs(signs@w)
        counts+=(v>=reference-1.e-12).sum(0)
        any_max+=(v.max(1)[:,None]>=reference-1.e-12).sum(0)
    alltests=[]
    for r,ct,mt in zip(rows.values(),counts,any_max,strict=True):
        r["gap"].update(sign=float(ct/(DRAWS+1)),max_all=float(mt/(DRAWS+1)))
        alltests.extend([r["ordinary"],r["gap"]])
    hits=int(st.correct(alltests,"holm"))
    return dict(rows=rows,tests=len(alltests),hits=hits)


def deeper(a,t,traits,parts):
    raw=a.raw
    x,score,h,z=io.dosage(raw).T
    ok,d=restrict(t)
    data={}
    for key in ("all","pe","relative_pe","non_pe","relative_lysope18","tag"):
        pair=traits[key]
        sel=ok&np.isfinite(pair).all(1)
        if sel.sum()<70:
            continue
        y=pair[sel]
        change=(y[:,1]-y[:,0])/y[:,1].std(ddof=1)
        c=a.controls["full"][sel]
        u,v,s=x[sel],z[sel],d[sel]
        g=pd.factorize(a.groups[sel])[0]
        design=np.c_[c,u,v,u*s,v*s]
        drop=dt.deletions(design,u*v,s,change,g)
        # Add assay coverage, timing, the earlier profile and other stool measures.
        alt=np.c_[pa.risk.designs(t)["combined_timing"][sel],a.y[sel,0],h[sel],score[sel]]
        r=lp.moderation(alt,u,v,change,g,s)
        contrast=dt.split_test(c,u,v,change,g,s.astype(bool))
        data[key]=dict(deletion=drop,extra=r,unconstrained=contrast)
    return data


def main():
    io.preflight()
    io.result("history_panel")
    a,t,(_,waves,_,parts),_=pa.serum()
    panel,classes=panels(t,waves,parts[-2][("lipid","fiber")])
    proxy=lp.exposures(t,parts)
    r=evaluate(a,t,panel,proxy)
    sensitivity=deeper(a,t,panel,parts)
    print("CLASS",classes,"HOLM",r["tests"],r["hits"])
    for key,row in r["rows"].items():
        if key.endswith(".full.plant.change"):
            gap=row["gap"]
            print(key.split(".")[0],row["n"],*[round(row[k]["beta"],4) for k in ("ordinary","zero","one")],
                  *[round(gap[k],6) for k in ("beta","p","sign","max_all","holm")])
    for k,v in sensitivity.items():
        print(k,*[round(v["deletion"][j],4) for j in ("min","max")],
              *[round(q[j],6) for q in (v["extra"]["gap"],v["unconstrained"]["contrast"])
                for j in ("beta","p")])
    io.save(__file__,dict(seed=SEED,draws=DRAWS,classes=classes,deep=sensitivity,**r),
            ["panels.py","interaction_stats.py","history_panel.py","multi_score.py","lysope_detail.py",
             "lysope_specificity.py","dxa_timing.py"],["history_panel","lysope_specificity"])


if __name__=="__main__":
    main()
