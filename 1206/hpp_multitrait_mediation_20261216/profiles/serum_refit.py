"""Refit the food, microbial and paired serum projections under a joint family bootstrap.

Resample shared donors once across questionnaire calibration and microbiome
training. Redo imputation, robust scaling, both ridge projections, microbial
taxon support, and five out-of-fold fits. Resample test families separately.
Keep assay columns, timing, inclusion rules and design columns fixed. These
ranges describe resampling stability conditional on the analysis plan.
    python -B profiles/serum_refit.py
"""
from pathlib import Path
import os
import time
import sweep as s
import fiber_joint_refit as j
import serum_intervals as b
import serum_forward as m
import serum_exposure as e
import numpy as np
import pandas as pd
from inventory import WORK, FAM, check, sha, write
from scores import EPS, confounders
from paths import zscore, clipped

OUT=WORK/"serum_refit"
DRAWS=1999
SEED=742641


def indices(groups,rng=None):
    check(len(groups)>0 and min(np.min(u) for u in groups)>=0,"group codes")
    n=max(np.max(u) for u in groups)+1
    if rng is None:
        return [np.arange(len(u)) for u in groups]
    count=np.bincount(rng.integers(n,size=n),minlength=n)
    return [np.repeat(np.arange(len(u)),count[u]) for u in groups]


def survey_fit(v,y,test,ix):
    fit=e.learn(v[ix],y[ix],"predicted")
    return e.transform(test,fit["scale"])@np.asarray(fit["weights"])+fit["intercept"]


def serum_fit(raw,test,mask,adj,ids,fiber,gut):
    v=raw[ids]
    lo,hi=np.nanquantile(v,[.01,.99],axis=0)
    w=np.clip(v,lo,hi)
    sd=np.nanstd(w,axis=0)
    check(np.isfinite(sd).all(),"serum scales")
    flat=sd<=1.e-11
    lim=lo,hi,np.nanmean(w,axis=0),np.where(flat,1.,sd)
    z,frac=s.scale_apply(v,lim)
    a,cover=s.scale_apply(test,lim)
    use=mask[ids]
    check(cover.min()>=s.MIN_FRACTION and frac[use].min()>=s.MIN_FRACTION,"held assays")
    z[:,flat]=0.
    a[:,flat]=0.
    x,micro=zscore(clipped(np.column_stack([fiber[ids],gut])[use])).T
    c=np.column_stack([adj[ids[use]],x,frac[use]])
    y=a@s.ridge_direction(z[use],micro,c)
    return y.reshape(2,-1).T,int(flat.sum())


def prepare():
    t,waves,_,parts=m.locked()
    d,q,tr,_,_,family,taxa,_,spec,fit=parts
    u=d.loc[fit]
    v=t.loc[m.selected(t)]
    cols=spec[("lipid","fiber")][0]
    cgm=spec[("cgm","fiber")][0]
    survey=(e.predictors(q.loc[tr]).to_numpy(float),d.loc[tr,"fiber"].to_numpy(float),
            e.predictors(v).to_numpy(float))
    who=family.reindex(d.index)
    pool=who.loc[tr|fit].unique()
    check(not set(pool)&set(v[FAM]),"training families")
    joint=[pd.Index(pool).get_indexer(who.loc[k]) for k in (tr,fit)]
    ref=v[["x_predicted","micro","serum0","serum1"]].to_numpy(float)
    ab,names=s.abundance(d)
    new,rows=m.stool(v,taxa)
    check(names==taxa and rows.equals(v.index),"family bootstrap alignment")
    log=np.ascontiguousarray(np.log(np.vstack([ab[fit],new])+EPS).T)
    obs=np.ascontiguousarray((ab[fit]>0).T,dtype=np.float32)
    train=(log,obs,confounders(u,np.ones(len(u),bool)),u[["fiber"]].to_numpy(float))
    y=s.training_panel(d.loc[d.role.eq("discovery")]).loc[u.index]
    raw=y[cols].to_numpy(float)
    test=np.vstack([w.loc[v.index,cols].to_numpy(float) for w in waves])
    cc=y[cgm].notna().mean(axis=1).to_numpy()
    mask=(u.device.notna().to_numpy()&(cc>=s.MIN_FRACTION)
          &(np.isfinite(raw).mean(axis=1)>=s.MIN_FRACTION))
    sel=u.loc[mask]
    check(len(sel)==spec[("lipid","fiber")][-1],"training eligibility")
    c=np.column_stack([confounders(sel,np.ones(len(sel),bool),True),sel[s.FOLD].to_numpy(float),cc[mask]])
    adj=np.zeros((len(u),c.shape[1]))
    adj[mask]=c
    serum=raw,test,mask,adj
    return joint,survey,train,u.cv_fold.to_numpy(int),serum,pd.factorize(v[FAM])[0],m.covariates(v),ref


def one(inputs,rep):
    groups,survey,train,fold,serum,g,c,ref=inputs
    rng=np.random.default_rng(np.random.SeedSequence([SEED,rep])) if rep else None
    iq,im=indices(groups,rng)
    it,=indices([g],rng)
    x=survey_fit(*survey,iq)
    oof,micro=j.project(train,fold,im,len(g))
    y,flat=serum_fit(*serum,im,train[-1][:,0],oof)
    current=np.column_stack([x,micro,y])
    if rep==0:
        check(np.allclose(ref,current,atol=1.e-7),"all score replay")
    values=b.effects(c[it],current[it])
    # Separate movement of the trained directions from test-family resampling.
    if rep:
        for k,r in b.effects(c,current).items():
            values["training_"+k]=r
    else:
        values.update({"training_"+k:r for k,r in list(values.items())})
    return values,flat


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=m.OUT/"estimates.json"
    inputs=prepare()
    point,_=one(inputs,0)
    old=s.get(parent)["result"]["tests"]
    for k in (*m.TESTS,"prior"):
        check(np.isclose(point[k],old[k]["ab"]),"mediation replay")
    print("REFIT",*[len(z) for z in inputs[0]],len(inputs[-1]),DRAWS)
    cube=np.empty((DRAWS,len(point)))
    constants=0
    start=time.monotonic()
    for rep in range(1,DRAWS+1):
        row,flat=one(inputs,rep)
        check(list(row)==list(point),"terms")
        cube[rep-1]=list(row.values())
        constants+=int(flat>0)
        if rep in (1,10,50,DRAWS) or rep%100==0:
            print("DRAW",rep,round(time.monotonic()-start,2))
    stats=b.summary(point,cube)
    for k,r in stats.items():
        print(k,round(r["value"],6),np.round(r["limits"],6),r["positive"])
    print("CONSTANT DRAWS",constants)
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),intervals=sha(Path(b.__file__)),
                    joint=sha(Path(j.__file__)),seed=SEED,draws=DRAWS,constants=constants,stats=stats))
    print("SERUM REFIT VERIFIED",sha(dest))


if __name__=="__main__":
    main()
