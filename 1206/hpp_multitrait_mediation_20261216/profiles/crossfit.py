"""Cross the four microbial projections with independently trained lipid composites.

The original lipid target used the ordinary out-of-fold score in discovery.
Learn alternative targets with the same discovery subjects, folds and penalty.
The two evaluation panels are reused, so this is a sensitivity analysis.
    python -B profiles/crossfit.py
"""
import os
from pathlib import Path
import sharing as m
import sweep as s
import attenuation as a
import lipid_sets as lip
import numpy as np
import pandas as pd

from inventory import WORK, FAM, check, write, sha
from paths import clipped, zscore, grouped, orthogonal
from scores import confounders, clr
from panel_ranks.ranks import gap_bounds

OUT=WORK/"matched_profiles"
TARGETS=("original",*m.CORE)
PAIRS=(*TARGETS,"matched","swapped")


def oof(t,base,x,seed):
    """None of a family's dietary labels enter their own score or its scaling."""
    check(t.role.eq("discovery").all() and len(base)==len(t), "discovery")
    f=t.cv_fold.to_numpy(int)
    check(set(f)==set(range(5)) and t.groupby(FAM).cv_fold.nunique().max()==1, "family folds")
    fit=m.training_people(t)
    result=np.full((len(t),len(m.CORE)),np.nan)
    folds=[]
    for j in range(5):
        train=fit&(f!=j)
        test=f==j
        check(not set(t.loc[train,FAM])&set(t.loc[test,FAM]),"fold leakage")
        sel,b,meta=m.train(t.loc[train],base[train],x,seed+j,directions=1)
        def evaluate(rows):
            return clr(base[rows],sel)@b[:,:len(m.CORE)]
        score=evaluate(train)
        scale=score.std(0)
        check(scale.min()>1.e-9,"no dispersion")
        result[test]=(evaluate(test)-score.mean(0))/scale
        folds.append(dict(train=int(train.sum()),test=int(test.sum()),taxa=len(sel)))
    check(np.isfinite(result).all(),"OOF coverage")
    return result,folds


def refit(tr,y,yy,train_scores):
    """Same assay columns, transformations and coverage for all target models."""
    values={x:[] for x in m.DIETS}
    coverage=None
    audit={}
    for j,key in enumerate(TARGETS):
        tmp=tr.copy()
        if j:
            for x in m.DIETS:
                tmp["gut_"+x]=train_scores[x][:,j-1]
        fits=s.learn(tmp,y,["lipid"])
        for x in m.DIETS:
            spec=fits["lipid",x]
            v,obs=s.score_profile(yy,spec)
            if coverage is None:
                coverage=obs
                fields,limits,_,n=spec
            check(fields==spec[0] and n==spec[-1] and np.array_equal(limits,spec[1])
                  and np.array_equal(coverage,obs),"target design changed")
            values[x].append(v)
        audit[key]=s.fingerprint(fits)
    audit.update(lipids=len(fields),training=n)
    return {x:np.column_stack(values[x]) for x in m.DIETS},coverage,audit


def comparisons(v):
    """Input (subjects if needed, targets, scores). Compare on same or crossed targets."""
    i,j=m.CORE.index("body"),m.CORE.index("nutrition")
    p,q=TARGETS.index("body"),TARGETS.index("nutrition")
    body=np.concatenate([v[...,i],v[...,[p,q],i]],axis=-1)
    nutrition=np.concatenate([v[...,j],v[...,[q,p],j]],axis=-1)
    return np.stack([body-nutrition,body+nutrition],axis=-1)


def cross(q,x,z,y):
    """Outcomes and scores are each on an SD scale."""
    point,inf=zip(*(m.parallel(q,x,z,response) for response in y.T))
    pt,der=np.stack(point,axis=-2),np.stack(inf,axis=-2)
    check(np.allclose(pt[0],pt[0,:1]) and np.allclose(der[0],der[0,:,:1]),"a path")
    return pt,der


def run(role,d,scores,profiles,f,seed,prior=None):
    ok=d.role.eq(role).to_numpy()&np.isfinite(d[s.COV].to_numpy(float)).all(1)
    for x in m.DIETS:
        flags=np.isfinite(profiles[x])
        check(np.array_equal(flags.all(1),flags.any(1)),"outcome support")
        ok &= flags.all(1)
    t=d.loc[ok]
    g,levels=pd.factorize(t[FAM])
    check(len(levels)>100,"few families")
    q=orthogonal(np.column_stack([confounders(t,np.ones(len(t),bool)),f[ok]]))
    rows,vals,inf={},[],[]
    for x in m.DIETS:
        v=zscore(clipped(t[x].to_numpy(float)))
        z=zscore(clipped(scores[x][ok]))
        y=zscore(clipped(profiles[x][ok]))
        p,u=cross(q,v,z,y)
        if prior is not None:
            r=prior["results"][role]["rows"][x+"_profile"]
            check(r["n"]==len(t) and np.allclose(p[2,0],[r["ab"][k] for k in m.CORE],
                                                rtol=1.e-9,atol=1.e-9),"initial replay")
        rows[x]=dict(a=p[0,0].tolist(),b=p[1].tolist(),ab=p[2].tolist(),
                     correlation=np.corrcoef(y.T).tolist())
        vals.append(comparisons(p[2]))
        inf.append(comparisons(u[2]).reshape(len(t),-1))
    mat=grouped(np.column_stack(inf),g,len(levels))*np.sqrt(len(levels)/(len(levels)-1))
    sd,crit=a.intervals(mat,seed)
    intervals=np.stack(vals)[...,None]+(crit*sd.reshape(len(vals),len(PAIRS),2,1))*[-1,1]
    for tag,z,bounds in zip(m.DIETS,vals,intervals,strict=True):
        r=rows[tag]
        r["contrasts"]={}
        for key,v,c in zip(PAIRS,z,bounds,strict=True):
            lo,hi=gap_bounds(*c)
            gap=float(abs(v.sum()*.5)-abs((v[1]-v[0])*.5))
            check(lo<=gap<=hi,"absolute gap")
            r["contrasts"][key]=dict(point=gap,bounds=[lo,hi],signed=v.tolist(),joint=c.tolist())
            print("%-8s %s %-10s %4d body%+.5f nut%+.5f gap%+.5f [%+.5f,%+.5f]"%
                  (role,tag,key,len(t),v.sum()*.5,(v[1]-v[0])*.5,gap,lo,hi))
    return dict(n=len(t),families=len(levels),rows=rows,critical=crit,tests=len(sd))


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=m.OUT/"estimates.json"
    prior=s.get(parent)
    check(prior["code"]==sha(Path(m.__file__)) and prior["sweep"]==s.check_dirs(),"parent version")
    data=s.joined()
    train=data.role.eq("discovery").to_numpy()
    test=data.role.isin(s.EVAL).to_numpy()
    fit=m.training_people(data)
    check(np.all(train^test),"role partition")
    base,_=s.abundance(data)
    tr,y,d,yy=lip.data_load()
    check(tr.index.equals(data.index[train]) and d.index.equals(data.index[test])
          and d.index.equals(yy.index),"row order")
    train_scores,scores,folds={},{},{}
    for i,x in enumerate(m.DIETS):
        train_scores[x],folds[x]=oof(tr,base[train],x,20266500+10*i)
        sel,b,_=m.train(data.loc[fit],base[fit],x,20265101+i,directions=1)
        scores[x]=clr(base[test],sel)@b[:,:len(m.CORE)]
        print("FOLDS",x,folds[x],flush=True)
    profiles,f,meta=refit(tr,y,yy,train_scores)
    print("PROFILE CALIBRATION",meta["training"],meta["lipids"],flush=True)
    results={role:run(role,d,scores,profiles,f,99119+j,prior) for j,role in enumerate(s.EVAL)}
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),meta=meta,folds=folds,
                    targets=TARGETS,scores=m.CORE,results=results))
    print("MATCH VERIFIED",sha(dest))


if __name__=="__main__":
    main()
