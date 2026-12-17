"""Learn a stool projection solely from paired diet and stool changes.

Exclude all families in the repeated serum panel. Reconstruct two complete
diaries measured before each of two stools. Regress the within-person change
in fiber density on the change in the centered log-ratio stool composition.
Use the same fixed ridge penalty and an average two-visit prevalence rule.
Check prediction on held-out diary families. Apply the learned coefficients
to the first stool levels of the strict serum cohort without changing either
the food projection or the serum endpoint. This tests transfer of a change
direction to a level association. It does not impute an unobserved change.
    python -B profiles/serum_change_score.py
"""
from pathlib import Path
import os
import sweep as s
import resampling as r
import serum_forward as m
import serum_intervals as b
import serum_intervention as iv
import fiber_tracking as track
import numpy as np
import pandas as pd
from paths import clipped, zscore
from inventory import WORK, FAM, check, write, sha
from scores import EPS, confounders

OUT=WORK/"serum_change_score"
SEED=101739
DRAWS=1999
DIETS=("change","cochange")
ADJUST=("scheduled","size")
EXTRA=["d_upf","d_carb","d_protein","d_sodium"]


def transform(start,end,test):
    check(start.shape==end.shape and test.shape[1]==start.shape[1],"paired abundances")
    dx=np.log(end+EPS)-np.log(start+EPS)
    logs=np.ascontiguousarray(np.vstack([dx,np.log(test+EPS)]).T)
    obs=np.ascontiguousarray(((start>0).astype(float)+(end>0).astype(float)).T/2.,dtype=np.float32)
    return logs,obs


def prepare():
    panel,_,_,parts=m.locked()
    d,_,_,_,_,family,taxa=parts[:7]
    target=iv.a.enrich(panel.loc[iv.strict(panel)]).dropna(subset=iv.a.SIZE)
    allowed=d.r_ordered.eq(True)&~m.co.excluded(d,panel,family)
    v=track.rpt.visits(d.loc[allowed].copy()).dropna(subset=EXTRA)
    g,donors=pd.factorize(family.loc[v.index])
    gt,test=pd.factorize(target[FAM])
    check(not set(donors)&set(family.loc[panel.index]) and len(donors)>200,"change families")
    check(len(test)>=m.MIN and g.min()==gt.min()==0,"family codes")
    ab,names=s.abundance(d)
    held,ix=m.stool(target,taxa)
    check(names==taxa and ix.equals(target.index) and v.index.isin(d.index).all(),"abundance registry")
    now=ab[d.index.get_indexer(v.index)]
    later=track.second(v,taxa)
    log,obs=transform(now,later,held)
    shift=np.column_stack([v[track.SHIFT],v.role.eq("reserved"),v.role.eq("outside"),
                           (v.gut_date-v["last"]).dt.days/30,(v.r_gut_date-v.r_last).dt.days/30])
    c=np.column_stack([confounders(v,np.ones(len(v),bool)),shift])
    f=(v.r_fiber-v.fiber).to_numpy(float)[:,None]
    controls=v[EXTRA].to_numpy(float)
    train=(log,obs,c,controls,f)
    data=target[["x_predicted","micro","serum0","serum1"]].to_numpy(float)
    designs={k:iv.design(target,k) for k in ADJUST}
    return train,g,data,designs,gt


def project(train,ids,held,key):
    logs,obs,c,diet,f=train
    if key=="cochange":
        c=np.column_stack([c,clipped(diet,ids)])
    else:
        check(key=="change","change specification")
    z,n=r.ridge(logs,obs,c,f,ids,held)
    return z[:,0],n


def validation(train,g):
    logs,obs,c,diet,f=train
    out={k:[] for k in DIETS}
    rng=np.random.default_rng(SEED)
    for _ in range(10):
        group=rng.permutation(g.max()+1)[g]%5
        for key in DIETS:
            pred=np.empty(len(g))
            for j in range(5):
                fit=np.flatnonzero(group!=j)
                test=np.flatnonzero(group==j)
                check(not set(g[fit])&set(g[test]),"fold families")
                pred[test],_=project(train,fit,test,key)
            ctrl=c if key=="change" else np.column_stack([c,clipped(diet)])
            z=b.residual(ctrl,zscore(clipped(np.column_stack([f,pred]))))
            out[key].append(float(np.corrcoef(z.T)[0,1]))
    return out


def one(train,data,designs,ids,ix):
    out={}
    test=len(train[-1])+np.arange(len(data))
    ref={k:b.effects(c[ix],data[ix]) for k,c in designs.items()}
    for label in DIETS:
        z,n=project(train,ids,test,label)
        v=data[ix].copy()
        out[label+".correlation"]=np.corrcoef(z[ix],v[:,1])[0,1]
        out[label+".features"]=n
        v[:,1]=z[ix]
        for key,c in designs.items():
            row=b.effects(c[ix],v)
            terms={k:row[k] for k in ("a","b","follow","prior","conditioned","outcome_adjusted","change")}
            terms["difference"]=row["follow"]-ref[key]["follow"]
            out.update({label+"."+key+"."+k:a for k,a in terms.items()})
    return out


def refit(train,g,data,designs,gt,draws=DRAWS):
    pt=one(train,data,designs,np.arange(len(g)),np.arange(len(gt)))
    a,b1=b.resampler(g),b.resampler(gt)
    rng=np.random.default_rng(SEED+1)
    cube=np.empty((draws,len(pt)))
    for j in range(draws):
        row=one(train,data,designs,a(rng),b1(rng))
        cube[j]=list(row.values())
        if draws>=250 and (j==0 or (j+1)%250==0):
            print("REFIT",j+1)
    return b.summary(pt,cube)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=iv.OUT/"estimates.json"
    other=track.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(iv.__file__)) and
          s.get(other)["code"]==sha(Path(track.__file__)),"paired diary methods")
    train,g,data,designs,gt=prepare()
    old=s.get(parent)["models"]["scheduled"]
    check(old["n"]==len(gt) and old["nf"]==gt.max()+1,"strict cohort")
    print("LEARN",len(g),g.max()+1,"TEST",len(gt),gt.max()+1)
    cv=validation(train,g)
    for k,row in cv.items():
        print("OUT OF FOLD",k,np.round(np.quantile(row,[0,.5,1]),6))
    rows=refit(train,g,data,designs,gt)
    for k,v in rows.items():
        print(k,round(v["value"],6),np.round(v["limits"],6),v["positive"])
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),tracking=sha(other),
                    resampling=sha(Path(r.__file__)),n=len(g),nf=int(g.max()+1),
                    evaluation=len(gt),cv=cv,rows=rows,seed=SEED,draws=DRAWS))
    print("SERUM CHANGE SCORE VERIFIED",sha(dest))


if __name__=="__main__":
    main()
