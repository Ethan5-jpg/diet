"""Same-family comparison in the subset with earlier and later DXA.

Evaluate the four anchors and DXA change with or without earlier DXA.
For descriptive prediction repeat five-fold family partitions across ALL
eligible paired exams. This is internal cross-validation distinct from
the two fixed evaluation panels. Never fit anything to held-out outcomes.
Extrema across partitions measure split sensitivity, not confidence limits.
    python -B profiles/fiber_paired_panel.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_anchor as a
import fiber_partition as p
import fiber_forward as f
import fiber_preexposure as h
import fiber_increment as inc
import numpy as np
import pandas as pd
from inventory import WORK, FAM, check, sha, write
from paths import many, clipped, zscore, adjusted, orthogonal

OUT=WORK/"fiber_paired_panel"
SEED=824611
REPEATS=10
MODELS={"base":"","gut":"g","serum":"s","cgm":"c","prior":"p","prior_gut":"pg",
        "prior_serum":"ps","prior_cgm":"pc","prior_all":"pscg"}
REF=("stool","diary")
LABELS=(*h.Y,"earlier_ratio","change")


def folds(g,roles,rng,nfold=5):
    ids=np.unique(g)
    check(np.array_equal(ids,np.arange(len(ids))),"group codes")
    first=np.unique(g,return_index=True)[1]
    labels=roles[first]
    check((labels[g]==roles).all(),"mixed role")
    parts=np.full(len(ids),-1,int)
    for k in np.unique(labels):
        subset=rng.permutation(np.flatnonzero(labels==k))
        parts[subset]=np.arange(len(subset))%nfold
    check(set(parts)==set(range(nfold)),"partition")
    return parts[g]


def scores(y,preds):
    check(np.isfinite(preds).all() and preds.shape[2]==len(MODELS),"predictions")
    den=np.sum((y-y.mean(0))**2,axis=0)
    check(den.min()>1.e-8,"outcome variance")
    results={}
    for j,key in enumerate(inc.OUTCOMES):
        err=preds[:,:,:,j]-y[None,:,None,j]
        r2=100.*(1.-np.sum(err**2,axis=1)/den[j])
        by=dict(zip(MODELS,r2.T,strict=True))
        tab={}
        for label,v in by.items():
            ref="prior" if label.startswith("prior_") else "base"
            diff=v-by[ref]
            tab[label]=dict(r2=round(float(v.mean()),8),reference=ref,
                            gain=round(float(diff.mean()),8),low=round(float(diff.min()),8),
                            high=round(float(diff.max()),8))
        results[key]=tab
    return results


def predict(t,cal,ref,g):
    n=len(g)
    rng=np.random.default_rng(SEED)
    roles=t.role.to_numpy()
    out=np.full((REPEATS,n,len(MODELS),2),np.nan)
    for j in range(REPEATS):
        split=folds(g,roles,rng)
        for k in range(5):
            train=split!=k
            check(not set(g[train])&set(g[~train]),"family leak")
            base,blocks,y=inc.design(t,cal,train,ref)
            for i,selected in enumerate(MODELS.values()):
                z=np.column_stack([base,*[blocks[l] for l in selected]])
                out[j,~train,i,:]=np.column_stack([inc.fc.penalized(z,u,train,inc.PENALTY) for u in y.T])
    return scores(y,out)


def association(c,x,m,y,g,labels):
    fit=many(orthogonal(c),x,m,y,g)
    return {k:dict(a=float(fit["a"]),b=float(fit["b"][i]),ab=float(fit["ab"][i]),
                   se=float(fit["sab"][i]),p=float(fit["joint"][i])) for i,k in enumerate(labels)}


def analyze(t,cal,ref):
    g,units=pd.factorize(t[FAM])
    row=dict(n=len(t),nf=len(units))
    if len(units)<f.MIN:
        return row
    z=cal["fatmass"].loc[t.index]
    c=a.cov_blocks(t,z,"with_cgm")["size"]
    c=np.column_stack([c,(t.gut_date-z[ref+"_date"]).dt.days/365,clipped(t[p.NUT].to_numpy(float)),
                       t[s.BEHAV+s.MED].to_numpy(float)])
    x,m=zscore(clipped(t[["fiber","m_fwd"]].to_numpy(float))).T
    days,sd,_=p.inputs(t,cal,ref)
    earlier=days["earlier"][1]
    later=days["full"][1]
    profile=zscore(clipped(t[["score_lipid","score_cgm"]].to_numpy(float)))
    y=np.column_stack([profile,(later/sd)[:,2:4],earlier[:,2]/sd[2],(later-earlier)[:,2]/sd[2]])
    y-=y.mean(axis=0)
    before=association(c,x,m,y,g,LABELS)
    after=association(np.column_stack([c,earlier[:,:2]]),x,m,y[:,:4],g,h.Y)
    check(np.isclose(before["ratio"]["ab"]-before["earlier_ratio"]["ab"],before["change"]["ab"]),
          "paired linear identity")
    timing=[(z[ref+"_date"]-t["first"]).dt.days,(z[ref+"_date"]-t.serum_day).dt.days,
            (z.later_date-t.gut_date).dt.days]
    return dict(**row,models=dict(before=before,after=after),prediction=predict(t,cal,ref,g),
                days=[float(v.median()) for v in timing])


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=inc.OUT/"estimates.json"
    prior=h.OUT/"estimates.json"
    for path,module in [(parent,inc),(prior,h)]:
        check(s.get(path)["code"]==sha(Path(module.__file__)),"profile code")
    d,cal,tr,ev,ab,_=f.input_data()
    t,meta=a.anchors(d,tr,ev,ab)
    check(meta==s.get(prior)["profiles"],"match")
    ok=a.eligible(t,cal["fatmass"].loc[t.index],"with_cgm")
    rows={ref:analyze(t.loc[ok&p.support(d,cal,ref).loc[t.index]],cal,ref) for ref in REF}
    tests=[v for z in rows.values() for tab in z.get("models",{}).values() for v in tab.values()]
    size=len(REF)*(len(LABELS)+len(h.Y))
    for v,w in zip(tests,adjusted([u["p"] for u in tests],size=size),strict=True):
        v["holm"]=float(w)
    print("PANEL",size,LABELS)
    for key,r in rows.items():
        print(key,r["n"],r["nf"],r.get("days"))
        for name,row in r.get("models",{}).items():
            print(name," ".join("%+.4f/%.4g"%(u["ab"],u["holm"]) for u in row.values()))
        for tag,tab in r.get("prediction",{}).items():
            print(tag," ".join("%s:%.4f"%(k,v["r2"]) for k,v in tab.items()))
            for k in ("gut","prior_gut","prior_serum","prior_cgm","prior_all"):
                v=tab[k]
                print(k,"gain %+.4f [%+.4f,%+.4f]"%(v["gain"],v["low"],v["high"]))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),preexposure=sha(prior),
                    seed=SEED,repeats=REPEATS,planned=size,panels=rows))
    print("PAIRED VERIFIED",sha(dest))


if __name__=="__main__":
    main()
