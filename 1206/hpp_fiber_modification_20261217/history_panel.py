"""Post hoc interaction with a reported dietary change during the prior 5 years.

Repeat across all paired molecules, three markers, four clocks and two
adjustment sets. Retain all lower-order terms and allow different prior-
outcome slopes. Compare an observed history contrast to other molecules
and markers, not significance in separate subgroups. No subgroup is an
intervention. The search itself was prompted by a sensitivity analysis.
"""
import study_io as io
import interaction_stats as st
import panels as pa
import multi_score as ms
import lysope_detail as ld
import serum_cohort as co
import numpy as np
import pandas as pd
from inventory import check,FAM

DRAWS=49999
SEED=370977


def history(c,x,z,d,y,g,prior=None):
    control=np.c_[c,x,z,d*x,d*z]
    if prior is not None:
        control=np.c_[control,prior,d*prior]
    return ms.score(control,x*z,d,y,g)


def matrix(a,t,waves,model):
    x,*markers=io.dosage(a.raw).T
    stable=t[co.STABLE]
    rows=[]
    arrays=[]
    for k in waves[0]:
        pair=np.column_stack([w.loc[t.index,k].to_numpy(float) for w in waves])
        ok=np.isfinite(pair).all(1)&stable.isin([0,1,2]).to_numpy()
        g,ids=pd.factorize(a.groups[ok])
        d=stable.loc[ok].ne(0).to_numpy(float)
        if len(ids)<60 or min(d.sum(),len(d)-d.sum())<30 or np.min(pair[ok].std(0))<1.e-9:
            continue
        # Use the same scaling as in the original complete-pair analysis.
        valid=np.isfinite(pair).all(1)
        y=pa.sf.scaled(pair[valid])[ok[valid]]
        design=a.controls[model][ok]
        stages=dict(follow=(y[:,1],None),prior=(y[:,0],None),
                    change=(y[:,1]-y[:,0],None),conditioned=(y[:,1],y[:,0]))
        for label,z in zip(io.MARKERS,markers,strict=True):
            for name,(target,past) in stages.items():
                r,u=history(design,x[ok],z[ok],d,target,g,past)
                entry=dict(trait=k,marker=label,phase=name,n=len(d),nf=len(ids),**r)
                rows.append(entry)
                v=np.zeros(a.nf)
                v[ids]=u
                arrays.append(v)
    return rows,np.column_stack(arrays)


def main():
    io.preflight()
    parent=io.result("lysope_specificity")["rows"]
    a,t,(_,waves,_,_),_=pa.serum()
    all_rows=[]
    arrays=[]
    by_model={}
    for model in ("basic","full"):
        rows,arr=matrix(a,t,waves,model)
        if model=="full":
            for r in rows:
                if r["trait"]==ld.FIELD and r["marker"]=="three":
                    v=parent["history.any."+r["phase"]]["gap"]
                    check(np.isclose(v["beta"],r["beta"]) and np.isclose(v["p"],r["p"]),"history")
        tests=ms.simulate(rows,arr,draws=DRAWS,seed=SEED)
        by_model[model]=dict(rows=rows,tests=tests)
        all_rows.extend(rows)
        arrays.append(arr)
        print("TESTED",model,len(rows),flush=True)
    # Use the same signs across designs for the overall reference maximum.
    w=np.column_stack(arrays)
    observed=np.abs(w.sum(0))
    largest=[]
    rng=np.random.default_rng(SEED)
    for i in range(0,DRAWS,384):
        sg=rng.integers(0,2,size=(min(384,DRAWS-i),len(w)),dtype=np.int8)*2.-1.
        largest.extend(np.abs(sg@w).max(1))
    mx=np.sort(largest)
    raw=io.adjusted([v["p"] for v in all_rows])
    for r,val,p in zip(all_rows,observed,raw,strict=True):
        r["max_both"]=float((1+DRAWS-np.searchsorted(mx,val-1.e-12))/(1+DRAWS))
        r["holm_both"]=float(p)
        check(r["max_both"]>=r["max_full"],"combined maximum")
    omni=[r for v in by_model.values() for r in v["tests"]]
    hits=int(st.correct(omni,"holm"))
    for model,v in by_model.items():
        best=min(v["rows"],key=lambda z:z["sign"])
        for r in v["rows"]:
            if r is best or (r["trait"]==ld.FIELD and r["marker"]=="three"):
                print(model,r["phase"],r["marker"],r["trait"],r["n"],
                      *[round(r[j],6) for j in ("beta","p","sign","max_local","max_full","max_both","holm_both")])
    print("HOLM",hits,len(omni))
    io.save(__file__,dict(models=by_model,total=len(all_rows),draws=DRAWS,seed=SEED,omnibus_hits=hits),
            ["panels.py","interaction_stats.py","multi_score.py","lysope_detail.py","dxa_timing.py"],
            ["lysope_specificity"])


if __name__=="__main__":
    main()
