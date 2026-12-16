"""Track fiber and gut scores within individuals over two ordered diaries.

Remove every family contributing two ordered visits before training, including
those without any clinical outcomes. Analyze paired logs with no endpoint
selection. Predefine a split-day error sensitivity and hold the two stools
together in every assessment family draw. A first-link check only.
The split-day correction assumes independent errors of the two estimates
of dietary change, uncorrelated with true changes and the other variables.
Actual dietary changes within either diary can violate this assumption.
    python -B profiles/fiber_tracking.py
"""
from pathlib import Path
import os
import time
import sweep as s
import fiber_forward as f
import fiber_calendar as fc
import resampling as r
import repeated as rpt
import numpy as np
import pandas as pd
from inventory import WORK, FAM, PID, DAY, check, sha, write, date, read
from features import FOOD
from scores import confounders, train_score, apply_score, EPS
from paths import adjusted, zscore, clipped, orthogonal, family_test
from transfer import second
from diary import splits
from longitudinal import SHIFT

OUT=WORK/"fiber_tracking"
SEED=621499
DRAWS=1999
ORDERS=("alternating","chronological")


def replicate(d):
    t=read(FOOD,DAY+["fiber_eligible","energy_eligible","fiber_g","energy_kcal","UPF_lower_pp"],d)
    t=t.loc[t.cohort.eq("10k")&t.fiber_eligible&t.energy_eligible].copy()
    t["date"]=date(t.date)
    t["density"]=1000*t.fiber_g/t.energy_kcal
    valid=d.days.ge(6)&d.r_days.ge(6)
    diff=[]
    for order in ORDERS:
        z=[]
        for stage in (rpt.INIT,rpt.AWAY):
            v=splits(t.loc[t.research_stage.eq(stage)],order).reindex(d.index)
            z.append(v[["fiber_A","fiber_B"]].to_numpy(float))
        delta=z[1]-z[0]
        check(np.array_equal(np.isfinite(delta).all(1),valid),"eligible paired diaries")
        diff.append(delta)
    return np.stack(diff,axis=1)


def prepare():
    d=s.joined()
    raw=d.r_ordered.eq(True)
    v=rpt.visits(d.loc[raw].copy()).dropna(subset=["d_upf","d_carb","d_protein","d_sodium"])
    use=fc.eligible(d)&d.role.eq("discovery")&~d[FAM].isin(d.loc[raw,FAM])
    t=d.loc[use]
    check(not set(t[FAM])&set(v[FAM]) and v.index.is_unique,"families")
    ab,taxa=s.abundance(d)
    now=ab[d.index.get_indexer(v.index)]
    later=second(v,taxa)
    c=confounders(t,np.ones(len(t),bool))
    labels=t[r.X].to_numpy(float)
    reference=train_score(ab[use],labels[:,0],c)
    scores=apply_score(np.vstack([now,later]),reference)
    log=np.ascontiguousarray(np.log(np.vstack([ab[use],now,later])+EPS).T)
    obs=np.ascontiguousarray((ab[use]>0).T,dtype=np.float32)
    base=confounders(v,np.ones(len(v),bool))
    shift=np.column_stack([v[SHIFT],v.role.eq("reserved"),v.role.eq("outside"),
                           (v.gut_date-v["last"]).dt.days/30,(v.r_gut_date-v.r_last).dt.days/30])
    extra=clipped(v[["d_upf","d_carb","d_protein","d_sodium"]].to_numpy(float))
    return ((log,obs,c,labels),pd.factorize(t[FAM])[0],pd.factorize(v[FAM])[0],scores,
            np.column_stack([base,shift]),extra,v[["fiber","r_fiber"]].to_numpy(float),replicate(v))


def link(c,diet,gut,g=None):
    q=orthogonal(c)
    a=zscore(clipped(np.column_stack([diet,gut])))
    x,y=(a-q@(q.T@a)).T
    xx=x@x
    beta=x@y/xx
    check(xx>1.e-9,"intake residual")
    if g is None:
        return float(beta),None
    u=x*(y-beta*x)/xx
    p,_,_=family_test(beta,u[:,None],g,int(g.max()+1),q.shape[1]+1)
    return float(beta),float(p[0])


def correction(c,blocks,dm):
    """If independent block errors hold, Var(avg)-Var(diff/2) removes their variance."""
    q=orthogonal(c)
    avg=blocks.mean(axis=1)
    delta=(blocks[:,0]-blocks[:,1])/2.
    u=np.column_stack([avg,delta,zscore(dm)])
    x,e,y=(u-q@(q.T@u)).T
    den=x@x-e@e
    sd=avg.var(ddof=1)-delta.var(ddof=1)
    naive=x@y/(x@x)*avg.std(ddof=1)
    adj=x@y/den*np.sqrt(sd) if den>0 and sd>0 else np.nan
    return naive,adj,den/(x@x)


def sample(data,rep):
    train,gt,gv,reference,base,extra,food,blocks=data
    rng=np.random.default_rng(np.random.SeedSequence([SEED,rep]))
    def draw(g):
        return r.resample(g,rng) if rep else np.arange(len(g))
    a,b=draw(gt),draw(gv)
    pred,n=r.ridge(*train,a,np.arange(len(gt),len(gt)+len(reference)))
    if rep==0:
        check(np.allclose(pred[:,0],reference,atol=1.e-8),"two-visit projection")
    m0,m1=np.split(pred[:,0],2)
    m0,m1=m0[b],m1[b]
    x0,x1=food[b].T
    dx,dm=x1-x0,m1-m0
    c=base[b]
    rich=np.column_stack([c,extra[b]])
    values,tests={},{}
    for name,cov,x,m in [
            ("first",c,x0,m0),("second",c,x1,m1),("within",c,dx,dm),
            ("within_diet",rich,dx,dm),("within_initial",np.column_stack([rich,x0,m0]),dx,dm),
            ("fiber_to_gut",np.column_stack([c,m0]),x0,m1),
            ("gut_to_fiber",np.column_stack([c,x0]),m0,x1),
            ("fiber_repeat",c,x0,x1),("gut_repeat",c,m0,m1)]:
        beta,p=link(cov,x,m,None if rep else gv)
        values[name]=beta
        if rep==0:
            tests[name]=p
    values["lag_difference"]=values["fiber_to_gut"]-values["gut_to_fiber"]
    keep=np.isfinite(blocks[b]).all(axis=(1,2))
    check(keep.sum()>=100,"two diaries of six or more days")
    for i,key in enumerate(ORDERS):
        obs,adj,reliability=correction(c[keep],blocks[b][keep,i],dm[keep])
        values[key+"_naive"]=obs
        values[key+"_corrected"]=adj
        values[key+"_reliability"]=reliability
    return values,tests,n,int(keep.sum())


def summary(point,tests,cube):
    out={}
    for (name,val),draws in zip(point.items(),cube.T,strict=True):
        w=draws[np.isfinite(draws)]
        good=len(w)>=.95*len(cube) and np.isfinite(val)
        out[name]=dict(value=round(float(val),8) if np.isfinite(val) else None,valid=len(w),
                       limits=[round(float(a),8) for a in np.quantile(w,[.025,.975])] if good else None,
                       positive=int((w>0).sum()))
    for name,h in zip(tests,adjusted(list(tests.values())),strict=True):
        out[name].update(holm=float("%.9g"%h),p=float("%.9g"%tests[name]))
    return out


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    s.check_dirs()
    parent=f.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(f.__file__)),"forward source")
    data=prepare()
    point,p,n,paired=sample(data,0)
    training,size=len(data[1]),len(data[2])
    nf=int(data[2].max()+1)
    print("TRAIN",training,"repeat",size,nf,"two long diaries",paired,"taxa",n)
    print("POINT",{k:round(float(v),5) for k,v in point.items()})
    start=time.monotonic()
    cube=np.empty((DRAWS,len(point)))
    for rep in range(1,DRAWS+1):
        got,_,_,_=sample(data,rep)
        check(list(point)==list(got),"registration")
        cube[rep-1]=list(got.values())
        if rep%250==0 or rep in (5,50,DRAWS):
            print("DRAW",rep,round(time.monotonic()-start,1))
    stats=summary(point,p,cube)
    for k,w in stats.items():
        print(k,w["value"],w["limits"],w["positive"],w.get("holm","-"))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),resampling=sha(Path(r.__file__)),
                    repeats=sha(Path(rpt.__file__)),results=stats,draws=DRAWS,seed=SEED,
                    training=training,evaluated=size,families=nf,long_diaries=paired))
    print("TRACKING VERIFIED",sha(dest))


if __name__=="__main__":
    main()
