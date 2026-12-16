"""Relearn the gut score with training-only covariances constrained to zero.

Fit the usual score or constrain conditional covariance with body size,
other diet measures, or both. Apply each untouched fit to the same follow-up
families. Covariance constraints need not transport and do not rule out
confounding. Resample development and evaluation families independently,
keeping serum and CGM outcome definitions, designs and response scales fixed.
    python -B profiles/fiber_constraints.py
"""
from pathlib import Path
import os
import time
import sweep as s
import fiber_anchor as a
import fiber_forward as f
import fiber_partition as p
import resampling as r
import sharing
import numpy as np
import pandas as pd
from paths import many, adjusted, zscore, clipped, orthogonal
from inventory import FAM, WORK, check, sha, write
from scores import confounders, EPS

OUT=WORK/"fiber_constraints"
SEED=983063
DRAWS=1999
METHOD=sharing.CORE
MARKERS=("serum","cgm","ratio","tissue")


def development(d,cal,tr,ev,ab):
    train=tr&d[r.NAMES].notna().all(1)
    for k in s.BODY:
        train &= a.before(d,d["base_"+k+"_date"],"stool")&d["base_"+k].gt(0)
    t=d.loc[train]
    check(len(t)>500 and not set(t[FAM])&set(d.loc[ev,FAM]),"development split")
    controls=t[["base_"+k if k in s.BODY else k for k in r.NAMES]].to_numpy(float)
    check(np.isfinite(controls).all(),"dated body size")
    c=confounders(t,np.ones(len(t),bool))
    logs=np.ascontiguousarray(np.log(np.vstack([ab[train],ab[ev]])+EPS).T)
    observed=np.ascontiguousarray((ab[train]>0).T,dtype=np.float32)
    data=(logs,observed,c,t[r.X].to_numpy(float))
    return data,controls,pd.factorize(t[FAM])[0]


def assessments(d,cal,tr,ev,ab):
    target,meta=a.anchors(d,tr,ev,ab)
    check(target.index.equals(d.index[ev]),"evaluation rows")
    z=cal["fatmass"].loc[target.index]
    use=a.eligible(target,z,"with_cgm")&p.support(d,cal).loc[target.index]
    t=target.loc[use]
    blocks=a.cov_blocks(t,z.loc[t.index],"with_cgm")
    ext=np.column_stack([blocks["size"],clipped(t[p.NUT].to_numpy(float)),t[s.BEHAV+s.MED].to_numpy(float)])
    y,_=p.components(np.column_stack([cal[k].later.loc[t.index] for k in p.MEASURES]))
    outcomes=zscore(np.column_stack([clipped(t[["score_lipid","score_cgm"]].to_numpy(float)),y[:,2:4]]))
    jobs={}
    def add(label,panel,c,v,keys):
        idx=panel.index.get_indexer(target.index)
        check((idx>=0).sum()==len(panel) and panel[FAM].nunique()>=f.MIN,"evaluation set")
        jobs[label]=(idx,c,v,keys)
    add("common",t,blocks["common"],outcomes,MARKERS)
    add("extended",t,ext,outcomes,MARKERS)
    more=clipped(t[["base_bmi","base_height","base_waist",*p.NUT[:-1]]].to_numpy(float))
    add("controls",t,confounders(t,np.ones(len(t),bool)),zscore(more),
        ("bmi","height","waist",*p.NUT[:-1]))
    for ref in ("stool","diary"):
        u=d.loc[p.support(d,cal,ref)]
        page,scale,_=p.inputs(u,cal,ref)
        for key in ("full","past_dxa","change"):
            c,v=page[key]
            add(ref+"_"+key,u,c,(v/scale)[:,[2]],("ratio",))
    return jobs,target.fiber.to_numpy(float),pd.factorize(target[FAM])[0],meta


def regression(c,v,y):
    """Jointly evaluate four separately fitted single-score regressions."""
    q=orthogonal(c)
    z=np.column_stack([v,y])
    z-=q@(q.T@z)
    x,m,w=z[:,0],z[:,1:v.shape[1]],z[:,v.shape[1]:]
    a=x@m/(x@x)
    u=m-x[:,None]*a
    b=(u.T@w)/(u*u).sum(axis=0)[:,None]
    return a[:,None]*b,a,b


def partial(c,m,y):
    q=orthogonal(c)
    z=np.column_stack([m,y])
    z-=q@(q.T@z)
    z/=np.linalg.norm(z,axis=0)
    return z[:,:m.shape[1]].T@z[:,m.shape[1]:]


def run(data,rep):
    train,ctrl,ga,jobs,x,gb=data
    rng=np.random.default_rng(np.random.SeedSequence([SEED,rep]))
    ids=r.resample(ga,rng) if rep else np.arange(len(ga))
    use=r.resample(gb,rng) if rep else np.arange(len(gb))
    dest=len(ga)+np.arange(len(gb))
    m,count=r.ridge(*train,ids,dest,ctrl)
    check(r.X[0]=="fiber","target index")
    a=np.column_stack([x,m[:,0,:]])
    point={}
    info={}
    for task,(idx,c,y,labels) in jobs.items():
        keep=use[idx[use]>=0]
        j=idx[keep]
        v=zscore(clipped(a[keep]))
        design=c[j]
        if task=="controls":
            out=partial(design,v[:,1:],y[j])
        else:
            out,alpha,beta=regression(design,v,y[j])
        for k,tag in enumerate(labels):
            for i,name in enumerate(METHOD):
                key=".".join([task,tag,name])
                point[key]=float(out[i,k])
                if rep or task=="controls":
                    continue
                gg=pd.factorize(gb[keep])[0]
                test=many(orthogonal(design),v[:,0],v[:,i+1],y[j,k],gg)
                check(np.isclose(test["ab"][0],out[i,k]),"coefficient")
                info[key]=dict(n=len(keep),p=float(test["joint"][0]),a=float(alpha[i]),b=float(beta[i,k]))
            point[".".join([task,tag,"both_minus_usual"])]=float(out[-1,k]-out[0,k])
    return point,info,count


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=p.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(p.__file__)),"partition")
    args=f.input_data()[:5]
    training=development(*args)
    jobs,x,gb,spec=assessments(*args)
    data=(*training,jobs,x,gb)
    point,tests,count=run(data,0)
    for v,h in zip(tests.values(),adjusted([w["p"] for w in tests.values()]),strict=True):
        v["holm"]=float(h)
    print("TRAIN",len(training[2]),count,"tests",len(tests),"summaries",len(point))
    for k,v in tests.items():
        if k.startswith("extended."):
            print(k,v["n"],"a %.3f b %.3f ab %.4f H %.3g"%(v["a"],v["b"],point[k],v["holm"]))
    start=time.monotonic()
    results=np.empty((DRAWS,len(point)))
    for rep in range(1,DRAWS+1):
        values,_,_=run(data,rep)
        check(list(values)==list(point),"result order")
        results[rep-1]=list(values.values())
        if rep in (1,20,100,DRAWS) or rep%250==0:
            print("SAMPLES",rep,round(time.monotonic()-start,1))
    check(np.isfinite(results).all(),"valid samples")
    rows={}
    for (k,value),v in zip(point.items(),results.T,strict=True):
        interval=np.round(np.quantile(v,[.025,.975]),8).tolist()
        rows[k]=dict(value=round(value,8),interval=interval,negative=int((v<0).sum()))
        if k in tests:
            rows[k].update({name:(round(x,12) if isinstance(x,float) else x)
                            for name,x in tests[k].items()})
        print(k,"%+.4f [%+.4f,%+.4f] H %.3g"%(value,*interval,rows[k].get("holm",-1.)))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),resampling=sha(Path(r.__file__)),
                    sharing=sha(Path(sharing.__file__)),seed=SEED,draws=DRAWS,training=len(training[2]),
                    profiles=spec,planned=len(tests),statistics=rows))
    print("CONSTRAINTS VERIFIED",sha(dest))


if __name__=="__main__":
    main()
