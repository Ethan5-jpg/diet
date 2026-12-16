"""Relearn the intestinal and serum projections under family resampling.

Both dietary scores share the same draws and fold assignments. Refit the
five out-of-fold scores, taxon support, clipping, scaling, the lipid weights
and all held-out regressions. Keep the assayed lipid panel and its eligibility
fixed to compare the same endpoint and populations. Percentile ranges describe
stability of the full fit. They are not post-selection confidence bounds.
    python -B profiles/resampling.py
"""
import os
import time
from pathlib import Path
import sweep as s
import sharing as m
import history as h
import time_panel as tp
import lipid_sets as lip
from inventory import FAM, PID, KEY, WORK, raw, read, check, write, date, sha
from scores import EPS, confounders
from paths import orthogonal, clipped, zscore
from refit import resample
from scipy.linalg import solve
import numpy as np
import pandas as pd

OUT=WORK/"resampling"
X=list(m.DIETS)
NAMES=s.BODY+m.NUTRIENTS
DRAWS=999
SEED=314153


def ridge(logs,obs,c,x,ids,project,controls=None):
    """Simultaneous two-target fit. CLR support in each bootstrap training sample."""
    counts=np.bincount(ids,minlength=len(c)).astype(np.float32)
    cols=np.flatnonzero((obs@counts)/len(ids)>=.1)
    check(len(cols)>5,"few features")
    data=logs[cols]
    def clr(rows):
        sub=data[:,rows].T
        return sub-sub.mean(1,keepdims=True)
    base=clr(ids)
    sd=base.std(0)
    check(sd.min()>1.e-9,"constant taxon")
    q=orthogonal(c[ids])
    def resid(v):
        return v-q@(q.T@v)
    z=resid(base/sd)
    diet=clipped(x[ids])
    f=resid((diet-diet.mean(0))/diet.std(0))
    rhs=z.T@f
    cross=None
    if controls is not None:
        others=resid(zscore(clipped(controls[ids])))
        cross=z.T@others/len(z)
        rhs=np.column_stack([rhs,cross])
    gram=z.T@z
    gram.flat[::len(gram)+1]+=len(z)
    fit=solve(gram,rhs,assume_a="pos")
    u=fit[:,:len(X)]
    if cross is None:
        w=u/sd[:,None]
        r=base@w
        return (clr(project)@w-r.mean(0))/r.std(0),len(cols)
    scores=[]
    for j,name in enumerate(X):
        b=[u[:,j]]
        for block in [s.BODY,m.NUTRIENTS,NAMES]:
            which=[i for i,k in enumerate(NAMES) if k in block and k!=name]
            v=cross[:,which]
            reg=fit[:,len(X):][:,which]
            lm=np.linalg.pinv(v.T@reg,rcond=1.e-10,hermitian=True)@(v.T@u[:,j])
            coef=u[:,j]-reg@lm
            check(abs(v.T@coef).max()<1.e-8,"failed constraint")
            b.append(coef)
        scores.append(np.column_stack(b)/sd[:,None])
    new=clr(project)@np.column_stack(scores)
    return new.reshape(len(project),len(X),len(m.CORE)),len(cols)


def calibrate(y,yy,ids,c,x,score):
    """Fixed assay set. All transformations and weights are re-estimated."""
    raw=y[ids]
    lo,hi=np.nanquantile(raw,[.01,.99],axis=0)
    val=np.clip(raw,lo,hi)
    mu,sd=np.nanmean(val,0),np.nanstd(val,0)
    check(np.isfinite(sd).all() and sd.min()>1.e-10,"lipid variation")
    limits=(lo,hi,mu,sd)
    z,coverage=s.scale_apply(raw,limits)
    take=coverage>=s.MIN_FRACTION
    new,frac=s.scale_apply(yy,limits)
    dirs=[]
    for j in range(len(X)):
        vx,vm=zscore(clipped(np.column_stack([x[ids,j],score[:,j]])[take])).T
        mix=np.column_stack([c[ids[take]],coverage[take],vx])
        dirs.append(s.ridge_direction(z[take],vm,mix))
    response=new@np.column_stack(dirs)
    return np.where(frac[:,None]>=s.MIN_FRACTION,response,np.nan)


def full_train(inputs,ids):
    logs,obs,c,x,other,fold,body,complete,y,yy,batch=inputs
    n=len(fold)
    check(ids.min()>=0 and ids.max()<n,"row in training")
    held=np.arange(n,n+len(yy))
    r=np.empty((len(ids),len(X)))
    k=[]
    for j in range(5):
        hit=fold[ids]==j
        check(hit.any(),"empty fold")
        r[hit],size=ridge(logs,obs,c,x,ids[~hit],ids[hit])
        k.append(size)
    target=calibrate(y,yy,ids,np.column_stack([c[:n],batch]),x,r)
    gut,_=ridge(logs,obs,c,x,ids,held)
    main,_=ridge(logs,obs,c,x,ids[body[ids]],held)
    alt,nsel=ridge(logs,obs,c,x,ids[complete[ids]],held,other)
    return (gut,main,alt,target),r,[*k,nsel]


def products(c,x,scores,y):
    """Rows are separate intermediate scores, columns are separate outcomes."""
    k=scores.shape[1]
    v=zscore(clipped(np.column_stack([x,scores,y])))
    q=orthogonal(c)
    e=v-q@(q.T@v)
    f,m,z=e[:,0],e[:,1:k+1],e[:,k+1:]
    coef=f@m/(f@f)
    r=m-f[:,None]*coef
    return coef[:,None]*(r.T@z)/(r*r).sum(0)[:,None]


def eval_role(arrays,models,j):
    base,device,full,x,assay,past,flags=arrays
    general,main,alt,lipid=models
    out={}
    def select(key):
        return j[flags[key][j]]
    a=select("primary")
    for i,name in enumerate(X):
        z=products(np.column_stack([base[a],assay[a,0]]),x[a,i],alt[a,i],lipid[a,i])[:,0]
        for k,r in zip(m.CORE,z,strict=True):
            out[name+"_"+k]=r
        out[name+"_gap"]=abs(z[1])-abs(z[2])
        out[name+"_signed"]=z[1]-z[2]
    b=select("history")
    cc=base[b]
    xx=x[b,1]
    z=main[b,1:2]
    out["prior_tg"]=products(cc,xx,z,past[b])[0,0]
    y=np.column_stack([lipid[b,1],full[b,2]])
    c=np.column_stack([cc,assay[b]])
    a=products(c,xx,z,y)[0]
    q=products(np.column_stack([c,clipped(past[b])]),xx,z,y)[0]
    for k,tag in enumerate(["profile","TAG"]):
        out[tag+"_base"]=a[k]
        out[tag+"_adjusted"]=q[k]
        out[tag+"_removed"]=a[k]-q[k]
    return out


def eval_overlap(arrays,models,j):
    """Pool the small three-outcome intersection with a panel indicator."""
    _,device,full,x,assay,_,flags=arrays
    _,_,alt,lipid=models
    b=j[flags["same"][j]]
    out={}
    for i,name in enumerate(X):
        y=np.column_stack([lipid[b,i],full[b,:2]])
        u=products(np.column_stack([device[b],assay[b,0]]),x[b,i],alt[b,i],y)
        for k,tag in enumerate(["lipid","fat","cgm"]):
            out[name+"_"+tag+"_same"]=u[0,k]
            out[name+"_"+tag+"_contrast"]=u[1,k]-u[2,k]
        direction=-1 if name=="fiber" else 1
        v=u[1]-u[2]
        out[name+"_difference"]=v[0]-direction*v[1]
        out[name+"_absolute_difference"]=abs(u[1,0])-abs(u[2,0])-abs(u[1,1])+abs(u[2,1])
    return out


def eval_time(data,gut,rows):
    c,x,p,q,valid=data
    j=rows[valid[rows]]
    v=clipped(np.column_stack([p[j],q[j]]))
    x0,r=x[j],gut[j,1:2]
    z=products(c[j],x0,r,np.column_stack([p[j],q[j]]))[0]
    f=products(np.column_stack([c[j],v[:,0]]),x0,r,q[j])[0,0]
    y=zscore(clipped(np.column_stack([x0,r])))
    delta=zscore(v[:,1]-v[:,0])
    Q=orthogonal(c[j])
    shift=m.parallel(Q,y[:,0],y[:,1:],delta)[0][2,0]
    return dict(past=z[0],future=z[1],forward=f,change=shift)


def panels(tr,y,d,yy):
    fit=s.learn(tr,y,["lipid"])
    weights=[fit["lipid",k] for k in X]
    cols=list(weights[0][0])
    check(tuple(cols)==weights[1][0],"shared assays")
    target=np.column_stack([s.score_profile(yy,v)[0] for v in weights])
    _,f=s.score_profile(yy,weights[0])
    tag,tf=lip.ranked_groups(y,yy,{"tag":lip.sets(y)["mean_tag"]})["tag"]
    assays=read(raw("lipid"),KEY+["collection_date"],d)
    assays=assays.loc[assays.cohort.eq("10k")&assays.research_stage.eq("00_00_visit")]
    serum=date(assays.set_index(PID,verify_integrity=True).collection_date).reindex(d.index)
    rawblood,_=h.read_clinical(d,"blood")
    daily=h.distinct(rawblood.dropna(subset=["date"]),[PID,"date"],["tg"]).reset_index()
    hist=h.history(d,daily,serum).reindex(d.index)
    valid=s.common_rows(d)&np.isfinite(target).all(1)
    same=valid&d[["meanCGM","fatmass","device"]].notna().all(1).to_numpy()
    history=valid&np.isfinite(tag)&hist.pre.notna().to_numpy()&hist.independent.eq(True).to_numpy()
    c=confounders(d,np.ones(len(d),bool))
    device=np.column_stack([confounders(d,np.ones(len(d),bool),True),d.holdout])
    features=np.column_stack([d.fatmass,d.meanCGM,tag])
    flags=dict(primary=valid,same=same,history=history)
    arrays=(c,device,features,d[X].to_numpy(float),np.column_stack([f,tf]),hist.pre.to_numpy(float),flags)
    return arrays,target,cols

def prepare():
    tr,y,d,yy=lip.data_load()
    data=s.joined()
    ab=s.abundance(data)[0]
    order=data.index.get_indexer(tr.index.append(d.index))
    check(order.min()>=0 and len(np.unique(order))==len(data) and
          data.groupby(FAM).role.nunique().max()==1 and tr.groupby(FAM).cv_fold.nunique().max()==1,
          "training leakage")
    arrays,target,cols=panels(tr,y,d,yy)
    n=len(tr)
    cv=tr.cv_fold.to_numpy(int)
    c=confounders(tr,np.ones(n,bool))
    logs=np.ascontiguousarray(np.log(ab[order]+EPS).T)
    obs=np.ascontiguousarray((ab[order[:n]]>0).T,dtype=np.float32)
    body=tr[s.BODY+s.X_NAMES].notna().all(1).to_numpy()
    complete=m.training_people(tr)
    train=(logs,obs,c,tr[X].to_numpy(float),tr[NAMES].to_numpy(float),cv,body,complete,
           y[cols].to_numpy(float),yy[cols].to_numpy(float),tr[s.FOLD].to_numpy(float))
    z,_=tp.data()
    check(z.index.isin(d.index).all(),"timed participants")
    check(d.loc[arrays[-1]["same"],FAM].nunique()>=100,"shared panel families")
    z=z.reindex(d.index)
    temporal=(np.column_stack([arrays[0],d.holdout]),d.upf.to_numpy(float),
              z.past_tg.to_numpy(float),z.future_tg.to_numpy(float),z.past_tg.notna().to_numpy())
    group=pd.factorize(tr[FAM])[0]
    groups={}
    for role in s.EVAL:
        ids=np.flatnonzero(d.role.eq(role).to_numpy())
        groups[role]=(ids,pd.factorize(d.iloc[ids][FAM])[0])
    ref=(tr[["gut_"+k for k in X]].to_numpy(float),d[["gut_"+k for k in X]].to_numpy(float),
         d[[k+"_ordinary" for k in X]].to_numpy(float),target)
    return (train,group,groups,arrays,temporal),ref


def draw(data,rep,ref=None):
    train,group,groups,arrays,temporal=data
    rng=np.random.default_rng(np.random.SeedSequence([SEED,rep]))
    def sample(groups):
        return np.arange(len(groups)) if rep==0 else resample(groups,rng)
    models,oof,sizes=full_train(train,sample(group))
    if ref is not None:
        for label,a,b in zip(("OOF","gut","ordinary","serum"),
                             (oof,models[0],models[1],models[3]),ref,strict=True):
            check(np.allclose(a,b,atol=1.e-8,rtol=1.e-7,equal_nan=True),"replay "+label)
    selections=[]
    results={}
    for role,(ids,g) in groups.items():
        j=ids[sample(g)]
        results[role]=eval_role(arrays,models,j)
        selections.append(j)
    results["overlap"]=eval_overlap(arrays,models,np.concatenate(selections))
    results["temporal"]=eval_time(temporal,models[0],np.concatenate(selections))
    return results,sizes


def anchors(original,groups,flags):
    x=s.get(m.OUT/"estimates.json")["results"]
    y=s.get(h.OUT/"estimates.json")["results"]
    z=s.get(tp.OUT/"estimates.json")["results"]["records"]
    support={}
    def verify(actual,expected,key):
        check(abs(actual-expected)<1.e-8,"estimate "+key)
    for role,(idx,_) in groups.items():
        o=original[role]
        sample={k:int(v[idx].sum()) for k,v in flags.items()}
        check(sample["primary"]==x[role]["rows"]["upf_profile"]["n"]
              and sample["history"]==y[role]["n"],"counts")
        support[role]=sample
        for k in X:
            for name in m.CORE:
                verify(o[k+"_"+name],x[role]["rows"][k+"_profile"]["ab"][name],name)
        prior=y[role]["estimates"]["ordinary"]
        verify(o["prior_tg"],prior["prior"]["ab"],"earlier TG")
        for tag,w in prior["targets"].items():
            for p,q in [("base","basic"),("adjusted","past"),("removed","removed")]:
                verify(o[tag+"_"+p],w["comparison"][q]["value"],tag+" "+p)
    check(sum(v["same"] for v in support.values())>=100,"overlap support")
    for k,v in original["temporal"].items():
        r=[a for a in z if (a["x"],a["outcome"],a["model"],a["clock"])==("upf","tg","all_days",k)]
        verify(v,r[0]["ab"],k)
    return support


def collect(pt,rows):
    result={}
    for role,z in pt.items():
        a=result[role]={}
        for name,value in z.items():
            b=np.array([r[role][name] for r in rows])
            check(np.isfinite(b).all() and np.std(b)>0,"resampling variation")
            lo,med,hi=np.quantile(b,[.025,.5,.975])
            a[name]=dict(point=float(value),median=float(med),percentiles=[float(lo),float(hi)],
                         positive=float(np.mean(b>0)))
            if name in ("upf_gap","upf_signed","prior_tg","profile_removed","TAG_removed",
                        "upf_difference","fiber_difference","upf_adjusted","profile_adjusted",
                        "upf_body","upf_nutrition") or role=="temporal":
                print("%-9s %-21s %+.5f med%+.5f [%+.5f,%+.5f] positive %.3f"%
                      (role,name,value,med,lo,hi,a[name]["positive"]))
    return result


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=s.check_dirs()
    data,ref=prepare()
    start=time.monotonic()
    original,sizes=draw(data,0,ref)
    info=anchors(original,data[2],data[3][-1])
    print("REPLAY VERIFIED",info,sizes,round(time.monotonic()-start,2),flush=True)
    rows,terms=[],[]
    for rep in range(1,DRAWS+1):
        v,n=draw(data,rep)
        rows.append(v)
        terms.append(n)
        if rep%50==0 or rep in (5,20,DRAWS):
            print("FAMILY REPLICATES",rep,round(time.monotonic()-start,1),flush=True)
    result=collect(original,rows)
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),sweep=parent,draws=DRAWS,seed=SEED,
                    support=info,results=result,taxa=np.quantile(terms,[.025,.5,.975],axis=0).tolist()))
    print("FULL FIT VERIFIED",sha(dest))


if __name__=="__main__":
    main()
