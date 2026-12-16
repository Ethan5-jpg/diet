"""Matched comparisons of three multivariate domains against multivariate CGM.

Match both training people and test people WITHIN each comparison. Learn on
the same out-of-fold microbiome score with the same design, penalty per person
and eligibility rules. Refit all five folds, the microbial score, domain
coefficients and each evaluation regression on resampled families. Hold the
assay panel, discovery scaling of phenotypes, folds and eligibility fixed.
Empirical resampling ranges quantify stability, not post-selection coverage.
    python -B profiles/balanced.py
"""
from pathlib import Path
import os
import time
import sweep as s
import resampling as r
import numpy as np
import pandas as pd
from scipy.linalg import solve
from inventory import WORK,FAM,check,sha,write
from scores import confounders,EPS
from paths import many,adjusted,orthogonal,clipped,zscore
from panel_ranks.ranks import gap_bounds

OUT=WORK/"balanced"
TAGS=("body","lipid","pressure")
X=r.X
DRAWS=999
SEED=931770


def train(z,w,c,food,microbe):
    """Return ridge weights for both outcomes with a common nuisance projection."""
    z0,w0=z,w
    zz,ww=[],[]
    for j in range(len(X)):
        x,m=zscore(clipped(np.column_stack([food[:,j],microbe[:,j]]))).T
        q=orthogonal(np.column_stack([c,x]))
        e=m-q@(q.T@m)
        for raw,target in ((z0,zz),(w0,ww)):
            u=raw-q@(q.T@raw)
            h=u.T@u
            h.flat[::len(h)+1]+=len(e)
            target.append(solve(h,u.T@e,assume_a="pos"))
    return np.column_stack(zz),np.column_stack(ww)


def bundle(data,ab,panels):
    check(data.index.is_unique and data.groupby(FAM).role.nunique().max()==1,"family split")
    mask=data.role.eq("discovery").to_numpy()
    tr=data.loc[mask]
    t=data.loc[~mask]
    check(t.role.isin(s.EVAL).all() and tr.groupby(FAM).cv_fold.nunique().max()==1,"roles or folds")
    n=len(tr)
    order=np.r_[np.flatnonzero(mask),np.flatnonzero(~mask)]
    logs=np.ascontiguousarray(np.log(ab[order]+EPS).T)
    obs=np.ascontiguousarray((ab[mask]>0).T,dtype=np.float32)
    x=tr[X].to_numpy(float)
    folds=tr.cv_fold.to_numpy(int)
    check(set(folds)==set(range(5)),"fold labels")
    group=pd.factorize(tr[FAM])[0]
    roles={}
    for k in s.EVAL:
        idx=np.flatnonzero(t.role.eq(k).to_numpy())
        roles[k]=(idx,pd.factorize(t.iloc[idx][FAM])[0])
    def controls(u):
        return confounders(u,np.ones(len(u),bool),True)
    ctrain=np.column_stack([controls(tr),tr[s.FOLD].to_numpy(float)])
    ctest=controls(t)
    flags=(t.device.notna()&t[s.COV].notna().all(axis=1)).to_numpy()
    pairs={}
    counts={}
    for tag in TAGS:
        (a,af),(b,bf)=panels[tag],panels["cgm"]
        f=np.column_stack([af,bf])
        ok=f.min(1)>=s.MIN_FRACTION
        valid=ok[:n]&tr.device.notna().to_numpy()
        use=ok[n:]&flags
        rec={"discovery":int(valid.sum()),"dimensions":[a.shape[1],b.shape[1]]}
        check(tr.loc[valid,FAM].nunique()>=200,"training support")
        arrays={}
        for k,(idx,_) in roles.items():
            j=idx[use[idx]]
            g,names=pd.factorize(t.iloc[j][FAM])
            check(len(names)>=100,"evaluation support")
            rec[k]=[len(j),len(names)]
            arrays[k]=g
        counts[tag]=rec
        pairs[tag]=(a,b,valid,use,np.column_stack([ctrain,f[:n]]),
                    np.column_stack([ctest,f[n:]]),arrays)
    general=confounders(tr,np.ones(n,bool))
    ref=tuple(u[["gut_"+k for k in X]].to_numpy(float) for u in (tr,t))
    return (logs,obs,general,x,folds,group,roles,t[X].to_numpy(float),pairs),counts,ref


def sample(data,rep,reference=None):
    logs,obs,c,x,folds,group,roles,diet,pairs=data
    rng=np.random.default_rng(np.random.SeedSequence([SEED,rep]))
    def draw(g):
        return np.arange(len(g)) if not rep else r.resample(g,rng)
    ids=draw(group)
    held=np.arange(len(x),len(x)+len(diet))
    oof=np.empty((len(ids),len(X)))
    for k in range(5):
        hit=folds[ids]==k
        oof[hit],_=r.ridge(logs,obs,c,x,ids[~hit],ids[hit])
    gut,_=r.ridge(logs,obs,c,x,ids,held)
    if reference is not None:
        for value,prior in zip([oof,gut],reference,strict=True):
            check(np.allclose(value,prior,atol=1.e-8),"microbial projection replay")
    chosen={k:z[draw(g)] for k,(z,g) in roles.items()}
    results={}
    for tag,(a,b,valid,use,c0,c1,groups) in pairs.items():
        sel=valid[ids]
        train_ids=ids[sel]
        u,v=train(a[train_ids],b[train_ids],c0[train_ids],x[train_ids],oof[sel])
        if rep==0:
            for j in range(len(X)):
                f,m=zscore(clipped(np.column_stack([x[train_ids,j],oof[sel,j]]))).T
                mix=np.column_stack([c0[train_ids],f])
                for panel,beta in ((a,u),(b,v)):
                    check(np.allclose(s.ridge_direction(panel[train_ids],m,mix),beta[:,j]),
                          "matched training replay")
        for role,idx in chosen.items():
            h=idx[use[idx]]
            y=a[held[h]]@u
            z=b[held[h]]@v
            q=orthogonal(c1[h])
            for j,name in enumerate(X):
                raw=np.column_stack([diet[h,j],gut[h,j],y[:,j],z[:,j]])
                e=zscore(clipped(raw))
                w=e-q@(q.T@e)
                xx,m=w[:,0],w[:,1]
                slope=xx@m/(xx@xx)
                err=m-slope*xx
                p=slope*(err@w[:,2:])/(err@err)
                key="/".join([role,tag,name])
                results[key]=dict(ab=p.tolist())
                if rep==0:
                    e0=many(q,e[:,0],e[:,1],e[:,2:],groups[role])
                    check(np.allclose(e0["ab"],p) and np.allclose(p,e0["total"]-e0["direct"]),"matched products")
                    results[key].update(a=float(slope),b=e0["b"].tolist(),joint=e0["joint"].tolist(),
                                        corr=float(e[:,2]@e[:,3]/(len(e)-1)))
    return results


def summarize(original,matrix):
    """Rows are synchronous draws. The last axis is other domain, then CGM."""
    expected=(len(s.EVAL)*len(TAGS)*len(X),2)
    check(matrix.shape[1:]==expected and np.isfinite(matrix).all(),"panel shape")
    pt=np.array([v["ab"] for v in original.values()])
    def signed(x):
        a,b=x[...,0],x[...,1]
        return np.stack([a-b,a+b],axis=-1)
    values,draws=signed(pt),signed(matrix)
    spread=draws.std(0,ddof=1)
    check(spread.min()>1.e-10,"bootstrap variance")
    crit=float(np.quantile(np.abs((draws-values)/spread).max((1,2)),.95,method="higher"))
    bounds=values[...,None]+crit*spread[...,None]*[-1,1]
    for i,(tag,z) in enumerate(original.items()):
        x,y=pt[i]
        a,b=np.abs(matrix[:,i]).T
        lo,hi=gap_bounds(*bounds[i])
        check(lo<=abs(x)-abs(y)<=hi,"absolute bounds")
        z.update(gap=float(abs(x)-abs(y)),projected=[lo,hi],signed=bounds[i].tolist(),
                 positive=float(np.mean(a>b)),ranges=np.quantile(a-b,[.025,.5,.975]).tolist(),
                 raw_ranges=np.quantile(matrix[:,i],[.025,.5,.975],axis=0).T.tolist())
    common={}
    for tag in TAGS:
        for x in X:
            u,v=[original["/".join([role,tag,x])] for role in s.EVAL]
            for j,kind in enumerate([tag,"cgm"]):
                key="/".join([tag,x,kind])
                valid=min(u["a"],v["a"],u["b"][j],v["b"][j])>0
                common[key]=dict(p=max(u["joint"][j],v["joint"][j]) if valid else 1.)
    for k,h in zip(common,adjusted([z["p"] for z in common.values()]),strict=True):
        common[k]["holm"]=float(h)
    return dict(rows=original,paired_replication=common,critical=crit,contrasts=values.size)


def prepare():
    info=s.get(s.SAVETO/"checks.json")
    check(s.check_dirs()==info["code"],"version")
    data=s.joined()
    tr=data.loc[data.role.eq("discovery")]
    d=data.loc[data.role.isin(s.EVAL)]
    y=s.training_panel(tr)
    specs=s.learn(tr,y)
    check(s.fingerprint(specs)==info["recipe"],"original discovery recipe")
    names=sorted({k for tag in (*TAGS,"cgm") for k in specs[tag,"upf"][0]})
    raw=pd.concat([y[names],s.assemble(d,names)[names]],verify_integrity=True)
    check(raw.index.equals(tr.index.append(d.index)),"assay alignment")
    panels={}
    for tag in (*TAGS,"cgm"):
        fields,limits=specs[tag,"upf"][:2]
        check(all(fields==specs[tag,k][0] and np.array_equal(limits,specs[tag,k][1]) for k in X),"assay scaling")
        panels[tag]=s.scale_apply(raw[list(fields)].to_numpy(float),limits)
    return bundle(data,s.abundance(data)[0],panels)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    data,counts,reference=prepare()
    start=time.monotonic()
    original=sample(data,0,reference)
    print("MATCHED SAMPLES",counts,round(time.monotonic()-start,2),flush=True)
    for k,v in original.items():
        print(k,"domain%+.5f CGM%+.5f"%tuple(v["ab"]),flush=True)
    draws=[]
    for j in range(1,DRAWS+1):
        z=sample(data,j)
        draws.append([z[k]["ab"] for k in original])
        if j in (5,20,DRAWS) or j%100==0:
            print("FAMILY REFITS",j,round(time.monotonic()-start,1),flush=True)
    result=summarize(original,np.stack(draws))
    for label,w in result["rows"].items():
        _,tag,x=label.split("/")
        p=[result["paired_replication"]["/".join([tag,x,k])]["holm"] for k in [tag,"cgm"]]
        print("%-26s gap%+.5f joint[%+.5f,%+.5f] q[%+.5f,%+.5f,%+.5f] gt%.3f H%.4g/%.4g"%
              (label,w["gap"],*w["projected"],*w["ranges"],w["positive"],*p))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(s.SAVETO/"checks.json"),
                    resampling=sha(Path(r.__file__)),draws=DRAWS,seed=SEED,counts=counts,**result))
    print("BALANCED VERIFIED",sha(dest))


if __name__=="__main__":
    main()
