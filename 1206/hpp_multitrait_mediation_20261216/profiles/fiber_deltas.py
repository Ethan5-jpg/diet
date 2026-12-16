"""Validate gut scores learned from longitudinal changes in other families.

Train in discovery families with a dated repeat diary and stool. Learn from
the baseline, from paired changes, or from changes controlling other dietary
changes. Test in separate families with the same marker definitions. Each
outcome model uses the first stool only. Use the second stool solely to test
the within-person first link. This is an internal transfer experiment.
    python -B profiles/fiber_deltas.py
"""
from pathlib import Path
import os
import time
import sweep as s
import fiber_anchor as a
import fiber_forward as f
import fiber_partition as p
import fiber_tracking as tracking
import repeated as rpt
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from longitudinal import SHIFT
from transfer import second, ridge_weights
from refit import resample
from paths import adjusted, many, zscore, orthogonal, clipped
from scores import EPS, confounders

OUT=WORK/"fiber_deltas"
METHODS=("entry","delta","delta_diet")
MARKERS=("earlier_lipid","earlier_cgm","later_balance","later_size")
MORE=["d_upf","d_carb","d_protein","d_sodium"]
SEED=697133
DRAWS=1999


def repeat_design(t):
    c=confounders(t,np.ones(len(t),bool))
    plus=np.column_stack([c,clipped(t[SHIFT].to_numpy(float)),
                          (t.gut_date-t["last"]).dt.days/30,
                          (t.r_gut_date-t.r_last).dt.days/30])
    return c,plus,np.column_stack([plus,clipped(t[MORE].to_numpy(float))])


def learn(data,idx):
    first,change,seen,c,levels,delta=data
    sel=np.flatnonzero(seen[idx].mean(0)>=.10)
    check(len(sel)>5,"taxon support")
    def matrix(z):
        h=z[np.ix_(idx,sel)]
        return h-h.mean(1,keepdims=True)
    x,y=matrix(first),matrix(change)
    weights=np.column_stack([ridge_weights(x,levels[idx],c[0][idx]),
                             ridge_weights(y,delta[idx],c[1][idx]),
                             ridge_weights(y,delta[idx],c[2][idx])])
    check(np.max(abs(weights.sum(0)))<1.e-8,"log contrasts")
    return sel,weights


def separated(t,test):
    allowed=~test[FAM].isin(t[FAM])
    check(not set(test.loc[allowed,FAM])&set(t[FAM]),"family overlap")
    return test.loc[allowed].copy()


def bundle():
    d,cal,tr,ev,ab,_=f.input_data()
    _,taxa=s.abundance(d)
    rep=rpt.visits(d.loc[d.r_ordered.eq(True)].copy()).dropna(subset=MORE)
    t=rep.loc[rep.role.eq("discovery")]
    test=separated(t,d.loc[ev|d.index.isin(rep.index)])
    again=rep.loc[rep.index.isin(test.index)]
    check(t[FAM].nunique()>150 and again[FAM].nunique()>=f.MIN and again.role.isin(s.EVAL).all(),
          "training and held-out visits")
    first=np.log(ab+EPS)
    last=np.log(second(rep,taxa)+EPS)
    ix=d.index.get_indexer(t.index)
    train=(first[ix],last[rep.index.get_indexer(t.index)]-first[ix],ab[ix]>0,repeat_design(t),
           t.fiber.to_numpy(float),t.d_fiber.to_numpy(float))
    pred=first[d.index.get_indexer(test.index)]
    diff=np.zeros_like(pred)
    at=test.index.get_indexer(again.index)
    diff[at]=last[rep.index.get_indexer(again.index)]-pred[at]
    h,meta=a.anchors(d,tr,ev,ab)
    h=separated(t,h)
    z=cal["fatmass"].loc[h.index]
    h=h.loc[p.support(d,cal).loc[h.index]&a.eligible(h,z,"with_cgm")]
    c=a.cov_blocks(h,z.loc[h.index],"with_cgm")
    full=np.column_stack([c["size"],clipped(h[p.NUT].to_numpy(float)),h[s.BEHAV+s.MED].to_numpy(float)])
    y,_=p.components(np.column_stack([cal[k].later.loc[h.index] for k in p.MEASURES]))
    y=zscore(np.column_stack([clipped(h[["score_lipid","score_cgm"]].to_numpy(float)),y[:,2:4]]))
    panels={}
    def add(name,sub,design,response,keys):
        lookup=sub.index.get_indexer(test.index)
        check(sub[FAM].nunique()>=f.MIN and (lookup>=0).sum()==len(sub),"panel")
        panels[name]=(lookup,design,response,keys)
    add("common",h,c["common"],y,MARKERS)
    add("extended",h,full,y,MARKERS)
    u=separated(t,d.loc[p.support(d,cal,"stool")])
    page,sd,_=p.inputs(u,cal,"stool")
    for name in ("full","past_dxa","change"):
        cov,obs=page[name]
        add(name,u,cov,(obs/sd)[:,[2]],("balance",))
    within=(again.index.get_indexer(test.index),repeat_design(again)[2],again.d_fiber.to_numpy(float))
    return (train,pd.factorize(t[FAM])[0],pd.factorize(test[FAM])[0],pred,diff,within,panels,
            test.fiber.to_numpy(float)),meta


def evaluate(c,x,m,y,g=None):
    v=zscore(clipped(np.column_stack([x,m])))
    q=orthogonal(c)
    vals=np.column_stack([v,y])
    vals-=q@(q.T@vals)
    w,z,vv=vals[:,0],vals[:,1:v.shape[1]],vals[:,v.shape[1]:]
    a=w@z/(w@w)
    r=z-w[:,None]*a
    ab=a[:,None]*(r.T@vv)/(r*r).sum(0)[:,None]
    if g is None:
        return ab,None
    stats=[many(q,v[:,0],k,y,g) for k in v[:,1:].T]
    check(np.allclose(np.stack([s["ab"] for s in stats]),ab),"replayed paths")
    return ab,np.stack([s["joint"] for s in stats])


def draw(data,iteration):
    train,ga,gb,pred,diff,within,jobs,food=data
    rng=np.random.default_rng(np.random.SeedSequence([SEED,iteration]))
    i=resample(ga,rng) if iteration else np.arange(len(ga))
    j=resample(gb,rng) if iteration else np.arange(len(gb))
    sel,weights=learn(train,i)
    m=pred[:,sel]@weights
    idx,c,dx=within
    part=j[idx[j]>=0]
    dm=diff[np.ix_(part,sel)]@weights
    values,tests={},{}
    for k,tag in enumerate(METHODS):
        subset=idx[part]
        group=pd.factorize(gb[part])[0] if not iteration else None
        v,prob=tracking.link(c[subset],dx[subset],dm[:,k],group)
        key="link."+tag
        values[key]=v
        if not iteration:
            tests[key]=dict(n=len(part),p=prob)
    for label,(idx,c,y,keys) in jobs.items():
        use=j[idx[j]>=0]
        subset=idx[use]
        group=pd.factorize(gb[use])[0] if not iteration else None
        ab,prob=evaluate(c[subset],food[use],m[use],y[subset],group)
        for l,col in enumerate(keys):
            for k,tag in enumerate(METHODS):
                name=".".join([label,col,tag])
                values[name]=float(ab[k,l])
                if not iteration:
                    tests[name]=dict(n=len(use),p=float(prob[k,l]))
            values[label+"."+col+".last_minus_first"]=float(ab[-1,l]-ab[0,l])
    return values,tests


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=tracking.OUT/"estimates.json"
    other=p.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(tracking.__file__)) and
          s.get(other)["code"]==sha(Path(p.__file__)),"study versions")
    data,meta=bundle()
    point,tests=draw(data,0)
    for w,h in zip(tests.values(),adjusted([v["p"] for v in tests.values()]),strict=True):
        w["holm"]=float(h)
    print("TRAIN",len(data[1]),"tests",len(tests),flush=True)
    dist=np.empty((DRAWS,len(point)))
    start=time.monotonic()
    for i in range(1,DRAWS+1):
        estimates,_=draw(data,i)
        check(list(estimates)==list(point),"result order")
        dist[i-1]=list(estimates.values())
        if i in (1,25,DRAWS) or i%250==0:
            print("SAMPLES",i,round(time.monotonic()-start,1))
    check(np.isfinite(dist).all(),"bootstrap results")
    rows={}
    for (k,v),obs in zip(point.items(),dist.T,strict=True):
        w=tests.get(k,{})
        r=rows[k]=dict(value=round(v,8),negative=int((obs<0).sum()),
                       interval=np.round(np.quantile(obs,[.025,.975]),8).tolist())
        r.update({name:(round(z,12) if isinstance(z,float) else z) for name,z in w.items()})
        print(k,w.get("n","-"),"%+.4f [%+.4f,%+.4f] H %.3g"%(v,*r["interval"],w.get("holm",-1)))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),partition=sha(other),seed=SEED,
                    training=len(data[1]),draws=DRAWS,planned=len(tests),profiles=meta,statistics=rows))
    print("DELTAS VERIFIED",sha(dest))


if __name__=="__main__":
    main()
