"""Quantify retraining variation for the paired diet-contrast comparisons.

Resample complete families within their original panel. Preserve fold membership,
the selected assay lists and the coverage rule. Recompute exposure scaling,
taxon support, five out-of-fold and final gut models, profile normalization,
matched ridge penalties, and all competing regressions on every draw. Report
the full default and matched comparisons including unstable estimates.
These are post-screen sensitivity distributions, not independent confirmation.
    python -B profiles/contrast_boot.py
"""
from pathlib import Path
import os
import time
import complexity as c
import resampling as r
import sweep as s
import numpy as np
import pandas as pd
from inventory import WORK,FAM,check,sha,write
from paths import clipped,zscore,orthogonal
from scores import confounders,EPS
from panel_ranks.ranks import gap_bounds

OUT=WORK/"contrast_boot"
DRAWS=999
SEED=420595
FIELDS=["upf","upf_high","fiber"]


def foods(v,ids):
    """Learn both contrasts without the omitted fold's diet observations."""
    axes=[]
    for j in range(2):
        raw=v[:,[j,2]]
        axes.append(c.split.axes(raw,c.split.calibration(raw[ids])))
    return np.stack(axes,axis=1)


def fit_microbe(logs,obs,base,folds,x,ids):
    n=len(folds)
    held=np.arange(n,len(x))
    indices=np.concatenate([ids,held])
    oof=np.full((len(indices),2),np.nan)
    for j in range(5):
        omit=folds[ids]==j
        train=ids[~omit]
        labels=foods(x[:n],train)[:,:,0]
        oof[:len(ids)][omit],_=r.ridge(logs,obs,base,labels,train,ids[omit])
    axes=foods(x,ids)
    oof[len(ids):],size=r.ridge(logs,obs,base,axes[:n,:,0],ids,held)
    check(np.isfinite(oof).all(),"complete projections")
    return np.concatenate([axes[indices],oof[:,:,None]],axis=2),size


def transform(raw,ids):
    """Original assay support, refitted winsorization and standardization."""
    a=raw[ids]
    lo,hi=np.nanquantile(a,[.01,.99],axis=0)
    val=np.clip(a,lo,hi)
    mu,sd=np.nanmean(val,0),np.nanstd(val,0)
    check(np.isfinite(sd).all() and sd.min()>1.e-10,"assay variation")
    return s.scale_apply(raw,(lo,hi,mu,sd))[0]


def bundle(tr,d,ab,raw):
    check(tr.role.eq("discovery").all() and d.role.isin(s.EVAL).all() and
          not set(tr[FAM])&set(d[FAM]) and d.groupby(FAM).role.nunique().max()==1 and
          tr.groupby(FAM).cv_fold.nunique().max()==1,"separation")
    n=len(tr)
    check(len(ab)==len(tr)+len(d) and all(len(a)==len(ab) for a in raw),"input sizes")
    fractions=np.column_stack([np.isfinite(t).mean(1) for t in raw])
    good=fractions.min(1)>=s.MIN_FRACTION
    def base(u):
        return confounders(u,np.ones(len(u),bool),True)
    valid=good[:n]&tr.device.notna().to_numpy()
    test=good[n:]&d.device.notna().to_numpy()&np.isfinite(d[s.COV].to_numpy(float)).all(1)
    train=np.column_stack([base(tr),fractions[:n],tr[s.FOLD].to_numpy(float)])
    hold=np.column_stack([base(d),fractions[n:]])
    names=[k for k in s.BODY+s.NUTRIENTS if k not in ("upf","fiber")]
    rich=d[names].to_numpy(float)
    flags=d[s.BEHAV+s.MED].to_numpy(float)
    roles={}
    for role in s.EVAL:
        idx=np.flatnonzero(d.role.eq(role).to_numpy())
        roles[role]=(idx,pd.factorize(d.iloc[idx][FAM])[0])
    x=np.vstack([tr[FIELDS].to_numpy(float),d[FIELDS].to_numpy(float)])
    check(np.isfinite(x).all(),"intake labels")
    micro=(np.ascontiguousarray(np.log(ab+EPS).T),np.ascontiguousarray((ab[:n]>0).T,dtype=np.float32),
           confounders(tr,np.ones(n,bool)),tr.cv_fold.to_numpy(int),x)
    return micro,raw,train,hold,rich,flags,valid,test,pd.factorize(tr[FAM])[0],roles


def regress(x,m,y,c):
    z=np.column_stack([x,m,y])
    q=orthogonal(c)
    u=z-q@(q.T@z)
    f,g=u[:,0],u[:,1]
    a=f@g/(f@f)
    e=g-f*a
    return a*(e@u[:,2:])/(e@e)


def draw(data,rep):
    micro,raw,train,hold,rich,flags,valid,test,group,roles=data
    n=len(group)
    rng=np.random.default_rng(np.random.SeedSequence([SEED,rep]))
    def indices(g):
        return r.resample(g,rng) if rep else np.arange(len(g))
    ids=indices(group)
    traits,size=fit_microbe(*micro,ids)
    v,w=[transform(t,ids) for t in raw]
    take=valid[ids]
    sel=ids[take]
    subsets={}
    for role,(idx,g) in roles.items():
        u=idx[indices(g)]
        j=u[test[u]]
        z=clipped(rich[j])
        z=(z-z.mean(0))/np.maximum(z.std(0),1.e-8)
        subsets[role]=(j,hold[j],np.column_stack([hold[j],z,flags[j]]))
    rows,edf={},[]
    for k,method in enumerate(c.BOUNDS):
        z=zscore(clipped(traits[:len(ids),k][take]))
        mix=np.column_stack([train[sel],z[:,:2]])
        left,right,_,pen=c.train(v[sel],w[sel],z[:,2],mix,[])
        edf.append(pen[0]["matched"])
        for role,(j,base,extra) in subsets.items():
            x,adjust,m=zscore(clipped(traits[len(ids)+j,k])).T
            y=zscore(clipped(np.column_stack([v[n+j]@left,w[n+j]@right])))
            for mode,cov in zip(s.MODEL,[base,extra],strict=True):
                ab=regress(x,m,y,np.column_stack([cov,adjust]))
                for l,kind in enumerate(c.METHODS):
                    rows["/".join((role,method,mode,kind))]=ab[[l,l+2]]
    return rows,[size,*edf]


def collect(point,cube):
    """Simultaneous ranges for 32 signed sums/differences; report absolute gaps too."""
    a=np.stack(list(point.values()))
    check(a.shape==(16,2) and cube.shape[1:]==a.shape and np.isfinite(cube).all(),"comparisons")
    combine=np.array([[1.,1.],[-1.,1.]])
    b,z=a@combine,cube@combine
    sd=z.std(0,ddof=1)
    check(sd.min()>1.e-10,"resampling spread")
    crit=float(np.quantile(np.abs((z-b)/sd).max((1,2)),.95,method="higher"))
    intervals=b[...,None]+crit*sd[...,None]*[-1,1]
    gaps=np.abs(cube[:,:,0])-np.abs(cube[:,:,1])
    positive=gaps>0
    rows={}
    for j,(key,v) in enumerate(point.items()):
        bounds=gap_bounds(*intervals[j])
        gap=float(abs(v[0])-abs(v[1]))
        check(bounds[0]<=gap<=bounds[1],"magnitude")
        rows[key]=dict(ab=v.tolist(),gap=gap,joint=bounds,positive=int(positive[:,j].sum()),
                       interval=np.quantile(gaps[:,j],[.025,.5,.975]).tolist(),
                       coefficients=np.quantile(cube[:,j],[.025,.5,.975],axis=0).T.tolist())
    keys=list(rows)
    both={}
    for key in keys:
        role,label=key.split("/",1)
        if role==s.EVAL[0]:
            cols=[keys.index(k+"/"+label) for k in s.EVAL]
            both[label]=int(positive[:,cols].all(1).sum())
    return dict(results=rows,critical=crit,comparisons=b.size,both=both)


def prepare():
    d=s.joined()
    tr=d.loc[d.role.eq("discovery")]
    ev=d.loc[d.role.isin(s.EVAL)]
    y=s.training_panel(tr)
    z=s.learn(tr,y,["lipid","cgm"])
    cols=[list(z[k,"upf"][0]) for k in ("lipid","cgm")]
    yy=s.assemble(ev,cols[0]+cols[1])
    obs=[np.vstack([y[k].to_numpy(float),yy[k].to_numpy(float)]) for k in cols]
    ix=d.index.get_indexer(tr.index.append(ev.index))
    check(ix.min()>=0 and len(np.unique(ix))==len(d),"alignment")
    return bundle(tr,ev,s.abundance(d)[0][ix],obs)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=c.OUT/"estimates.json"
    ref=s.get(parent)
    check(ref["code"]==sha(Path(c.__file__)) and s.check_dirs()==s.get(s.SAVETO/"checks.json")["code"],
          "input version")
    data=prepare()
    start=time.monotonic()
    original,sizes=draw(data,0)
    for key,point in original.items():
        role,label=key.split("/",1)
        prior=ref["results"][role]["rows"][label]["ab"]
        check(np.allclose(point,prior,atol=1.e-8,rtol=1.e-8),"point replay "+key)
    print("ALL PAIRS REPLAYED",len(original),sizes,round(time.monotonic()-start,2),flush=True)
    cases,details=[],[]
    for j in range(1,DRAWS+1):
        u,n=draw(data,j)
        cases.append([u[k] for k in original])
        details.append(n)
        if j in (5,20,DRAWS) or j%100==0:
            print("BOOT",j,round(time.monotonic()-start,1),flush=True)
    out=collect(original,np.array(cases))
    for k,r0 in out["results"].items():
        print("%-39s %+.5f joint[%+.5f,%+.5f] q[%+.5f,%+.5f,%+.5f] count%d"%
              (k,r0["gap"],*r0["joint"],*r0["interval"],r0["positive"]))
    print("BOTH",out["both"])
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),resampling=sha(Path(r.__file__)),
                    seed=SEED,draws=DRAWS,dimensions=np.quantile(details,[.025,.5,.975],axis=0).tolist(),**out))
    print("CONTRAST BOOT VERIFIED",sha(dest))


if __name__=="__main__":
    main()
