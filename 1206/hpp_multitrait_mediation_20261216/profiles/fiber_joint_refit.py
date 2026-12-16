"""Resample families and jointly relearn three directions on the four-anchor panel.

Keep calendar, assay columns, partition labels, design columns and DXA
transform fixed. Refit the microbial prevalence, CLR ridge and all five
out-of-fold predictions, then re-estimate both outcome scales and directions.
Resample the held-out families independently. Relative magnitudes and the
frequency of an ordering are stability checks, not probabilities of a true
ranking. Earlier outcomes predate the proposed mediator.
    python -B profiles/fiber_joint_refit.py
"""
from pathlib import Path
import time
import os
import sweep as s
import fiber_anchor as a
import fiber_forward as f
import fiber_partition as p
import fiber_preexposure as h
import fiber_markers as m
import resampling as r
import numpy as np
import pandas as pd
from inventory import WORK, FAM, check, sha, write
from paths import clipped, zscore, orthogonal
from scores import confounders, EPS

OUT=WORK/"fiber_joint_refit"
SEED=642893
DRAWS=1999
EXTRA=("waist","waist_height")


def prepare(d,cal,tr,ev,ab):
    target,meta=a.anchors(d,tr,ev,ab)
    z=cal["fatmass"].loc[target.index]
    v=target.loc[a.eligible(target,z,"with_cgm")&p.support(d,cal).loc[target.index]]
    t=d.loc[tr]
    check(not set(t[FAM])&set(v[FAM]) and t.groupby(FAM).cv_fold.nunique().max()==1,"families")
    logs=np.ascontiguousarray(np.log(np.vstack([ab[tr],ab[d.index.get_indexer(v.index)]])+EPS).T)
    obs=np.ascontiguousarray((ab[tr]>0).T,dtype=np.float32)
    c=confounders(t,np.ones(len(t),bool))
    diet=t[r.X].to_numpy(float)
    check(np.isfinite(diet).all() and r.X[0]=="fiber","foods")
    train=(logs,obs,c,diet)
    y=s.training_panel(d.loc[d.role.eq("discovery")]).loc[t.index]
    raw={}
    for tag in a.TRAITS:
        cols=[k for k in y if s.group(k)==tag]
        raw[tag]=y.loc[:,cols].to_numpy(float)
        keep,_=s.scale_fit(raw[tag])
        raw[tag]=[cols[i] for i in keep]
    data=s.assemble(v,[k for cols in raw.values() for k in cols])
    check(data.index.equals(v.index) and [len(t) for t in raw.values()]==meta["dimensions"],"profiles")
    assays=[(y[cols].to_numpy(float),data[cols].to_numpy(float)) for cols in raw.values()]
    active=t.device.notna().to_numpy()
    for x,_ in assays:
        active &= np.isfinite(x).mean(1)>=s.MIN_FRACTION
    check(active.sum()==meta["training"],"complete training")
    take=t.loc[active]
    use=np.column_stack([confounders(take,np.ones(len(take),bool),True),take[s.FOLD].to_numpy(float)])
    adj=np.zeros((len(t),use.shape[1]))
    adj[active]=use
    dx=p.components(np.column_stack([cal[k].later.loc[v.index] for k in p.MEASURES]))[0]
    comparators=[]
    for k in EXTRA:
        val,when=m.dated(cal,k,"entry")
        check(when.loc[v.index].eq(v.serum_day).all() and val.loc[v.index].notna().all(),"same draw date")
        comparators.append(val.loc[v.index])
    baseline=a.cov_blocks(v,z.loc[v.index],"with_cgm")
    extra=np.column_stack([clipped(v[p.NUT].to_numpy(float)),v[s.BEHAV+s.MED].to_numpy(float)])
    design=dict(core=baseline["common"],diet=np.column_stack([baseline["common"],extra]),
                full=np.column_stack([baseline["size"],extra]))
    fixed=v[["fiber","m_fwd","score_lipid","score_cgm"]].to_numpy(float)
    return (train,t.cv_fold.to_numpy(int),active,adj,assays,pd.factorize(t[FAM])[0],
            pd.factorize(v[FAM])[0],design,fixed,dx[:,2:4],np.column_stack(comparators))


def recalibrate(assays,ids,mask,adj,fiber,score,constants=None):
    """Assay scaling on all training observations, direction on joint support."""
    use=mask[ids]
    x,m=zscore(clipped(np.column_stack([fiber[ids],score])[use])).T
    spans=[]
    fractions=[]
    for y,yy in assays:
        raw=y[ids]
        lo,hi=np.nanquantile(raw,[.01,.99],axis=0)
        v=np.clip(raw,lo,hi)
        sd=np.nanstd(v,axis=0)
        check(np.isfinite(sd).all(),"scale")
        # A rare endpoint can be constant after clipping in one draw.
        # Keep coverage unchanged and force this column's direction to zero.
        flat=sd<=1.e-11
        if constants is not None:
            constants.append(int(flat.sum()))
        limits=(lo,hi,np.nanmean(v,axis=0),np.where(flat,1.,sd))
        fit,cov=s.scale_apply(raw,limits)
        test,valid=s.scale_apply(yy,limits)
        check(valid.min()>=s.MIN_FRACTION and cov[use].min()>=s.MIN_FRACTION,"coverage")
        fit[:,flat]=0.
        test[:,flat]=0.
        spans.append((fit[use],test))
        fractions.append(cov[use])
    c=np.column_stack([adj[ids[use]],x,*fractions])
    return np.column_stack([test@s.ridge_direction(fit,m,c) for fit,test in spans])


def project(data,fold,ids,n):
    oof=np.empty(len(ids))
    check(ids.min()>=0 and ids.max()<len(fold),"train only")
    for k in range(5):
        held=fold[ids]==k
        check(held.any(),"empty fold")
        oof[held]=r.ridge(*data,ids[~held],ids[held])[0][:,0]
    final=r.ridge(*data,ids,len(fold)+np.arange(n))[0][:,0]
    return oof,final


def estimate(c,z):
    q=orthogonal(c)
    v=z-q@(q.T@z)
    x,m=v[:,:2].T
    a=x@m/(x@x)
    u=m-x*a
    return a*(u@v[:,2:])/(u@u)


def trial(data,rep,constants=None):
    train,fold,active,adj,assays,tg,vg,c,reference,dx,anth=data
    rng=np.random.default_rng(np.random.SeedSequence([SEED,rep]))
    tr,ev=[r.resample(g,rng) if rep else np.arange(len(g)) for g in (tg,vg)]
    oof,gut=project(train,fold,tr,len(vg))
    profiles=recalibrate(assays,tr,active,adj,train[3][:,0],oof,constants)
    v=np.column_stack([reference[:,0],gut,profiles])
    if not rep:
        check(np.allclose(v,reference,atol=1.e-7),"matched score replay")
    z=zscore(np.column_stack([clipped(v[ev]),dx[ev],clipped(anth[ev])]))
    out={}
    for key,cov in c.items():
        full=key=="full"
        effects=estimate(cov[ev],z[:,:6] if full else z)
        names=h.Y if full else h.Y+EXTRA
        for label,value in zip(names,effects,strict=True):
            out[key+"."+label]=value
        w=abs(effects)
        for i,j in h.PAIRS:
            out[key+"."+names[i]+"_over_"+names[j]]=w[i]-w[j]
        if not full:
            for j,tag in enumerate(EXTRA,4):
                out[key+"."+tag+"_inside"]=min(w[j]-w[1],w[0]-w[j],w[2]-w[j])
    return out


def summary(reference,cube):
    check(len(reference)==cube.shape[1] and np.isfinite(cube).all(),"finite draws")
    result={}
    for (k,v),z in zip(reference.items(),cube.T,strict=True):
        lim=np.quantile(z,[.025,.50,.975])
        result[k]=dict(value=round(float(v),8),quantiles=lim.round(8).tolist(),
                       positive=int(np.sum(z>0)))
    return result


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=h.OUT/"estimates.json"
    info=s.get(parent)
    check(info["code"]==sha(Path(h.__file__)),"matched sample")
    data=prepare(*f.input_data()[:5])
    clock=time.monotonic()
    reference=trial(data,0)
    baseline=info["panels"]["all"]
    for label in h.MODELS:
        for k in h.Y:
            check(np.isclose(reference[label+"."+k],baseline["models"][label]["tests"][k]["ab"]),
                  "outcome replay")
    print("JOINT",len(data[5]),len(data[6]),DRAWS)
    cube=np.empty((DRAWS,len(reference)))
    constants=[]
    for rep in range(1,DRAWS+1):
        values=trial(data,rep,constants)
        check(list(values)==list(reference),"endpoints")
        cube[rep-1]=list(values.values())
        if rep in (5,50,DRAWS) or rep%250==0:
            print("DRAW",rep,round(time.monotonic()-clock,2))
    counts=(np.array(constants).reshape(DRAWS,2)>0).sum(0).tolist()
    print('DRAWS WITH CONSTANTS',counts)
    result=summary(reference,cube)
    for key,row in result.items():
        print(key,row["value"],row["quantiles"],row["positive"])
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),resampling=sha(Path(r.__file__)),
                    markers=sha(m.OUT/"estimates.json"),constants=counts,
                    seed=SEED,draws=DRAWS,training=len(data[5]),validation=len(data[6]),stats=result))
    print("JOINT VERIFIED",sha(dest))


if __name__=="__main__":
    main()
