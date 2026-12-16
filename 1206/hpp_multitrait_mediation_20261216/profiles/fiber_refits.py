"""Relearn the gut score inside a two-sample cluster bootstrap for later outcomes.

Resample whole training and evaluation families independently. The same draws
drive every clinical contrast and subgroup. Hold adjustment design, calendar,
outcome clipping and original response units fixed. Relearn taxon prevalence,
scaling, coefficients and assessment exposure/score clipping in every draw.
Ranges and sign frequencies are stability measures after exploration.
    python -B profiles/fiber_refits.py
"""
from pathlib import Path
import os
import time
import sweep as s
import fiber_forward as f
import fiber_echo as e
import fiber_partition as p
import resampling as r
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from paths import clipped, orthogonal, zscore
from scores import EPS, confounders

OUT=WORK/"fiber_refits"
DRAWS=1999
SEED=826057


def bundle(d,cal,tr,ev,ab):
    dev=d.loc[tr]
    val=d.loc[ev]
    check(not set(dev[FAM])&set(val[FAM]) and r.X[0]=="fiber","training split")
    logs=np.ascontiguousarray(np.log(np.vstack([ab[tr],ab[ev]])+EPS).T)
    obs=np.ascontiguousarray((ab[tr]>0).T,dtype=np.float32)
    c=confounders(dev,np.ones(len(dev),bool))
    tech=dev[r.X].to_numpy(float)
    check(np.isfinite(tech).all(),"intakes")
    training=(logs,obs,c,tech)
    tasks=[]
    ref_f=s.get(f.OUT/"estimates.json")["panels"]
    ref_p=s.get(p.OUT/"estimates.json")["panels"]
    ref_e=s.get(e.OUT/"estimates.json")["subsets"]

    def add(t,c,y,reference):
        lookup=t.index.get_indexer(val.index)
        check(np.sum(lookup>=0)==len(t) and t[FAM].nunique()>=f.MIN,"support")
        check(y.shape==(len(t),len(reference)),"contrast rows")
        tasks.append((lookup,c,y,reference))
    for ref in ("","stool","diary"):
        t=d.loc[p.support(d,cal,ref)]
        page=ref or "future"
        data,units,_=p.inputs(t,cal,ref)
        for name,(design,y) in data.items():
            if name=="size":
                continue
            previous=ref_p[page]["all"]["models"][name]
            expected={".".join([page,name,k]):previous[k]["ab"] for k in p.Y}
            add(t,design,y/units,expected)

    for k in ("tg","sos","whr","waist","ecg_hr"):
        for ref in ("","stool","diary"):
            z=cal[k]
            valid=z.later.notna()&ev
            if ref:
                valid &= z[ref].notna()
            t=d.loc[valid]
            if t[FAM].nunique()<f.MIN:
                continue
            page=ref or "unpaired"
            w=z.loc[t.index]
            y=f.measures(w,k,ref)
            c=f.covariates(t,w,ref)
            target=ref_f[page][k]["tests"]
            def lab(clock):
                return ".".join([page,k,clock])
            if ref:
                add(t,c,np.column_stack([y,y[:,1]-y[:,0]]),
                    {lab(h):target[h]["ab"] for h in ("prior","follow","change")})
                add(t,np.column_stack([c,y[:,0]]),y[:,1:],{lab("conditioned"):target["conditioned"]["ab"]})
            else:
                add(t,c,y,{lab("follow"):target["follow"]["ab"]})
    base=e.make(d,cal["sos"])
    for part,ok in e.groups(base).items():
        z=base.loc[ok]
        if z[FAM].nunique()<f.MIN:
            continue
        for key,c in e.designs(z,cal["sos"]).items():
            if key not in ("main","full"):
                continue
            past,after=e.measures(z,key)
            name=".".join(["scan",part,key])
            beta=ref_e[part]["models"][key]["conditioned"]["ab"]
            add(z,np.column_stack([c,past]),after[:,None],{name:beta})
    return (training,pd.factorize(dev[FAM])[0],pd.factorize(val[FAM])[0],
            val[["fiber","m_fwd"]].to_numpy(float),tasks)


def fit(c,v,y):
    q=orthogonal(c)
    r=np.column_stack([zscore(clipped(v)),y])
    r-=q@(q.T@r)
    x,m=r[:,:2].T
    a=x@m/(x@x)
    e=m-a*x
    check(e@e>1.e-9,"mediator residuals")
    return a*(e@r[:,2:])/(e@e)


def draw(data,rep):
    train,ga,gb,exposure,tasks=data
    rng=np.random.default_rng(np.random.SeedSequence([SEED,rep]))
    def sample(g):
        return r.resample(g,rng) if rep else np.arange(len(g))
    a,b=sample(ga),sample(gb)
    m,taxa=r.ridge(*train,a,np.arange(len(ga),len(ga)+len(gb)))
    if not rep:
        check(np.allclose(m[:,0],exposure[:,1],atol=1.e-8),"score replay")
    v=np.column_stack([exposure[:,0],m[:,0]])
    out={}
    for idx,c,y,ref in tasks:
        keep=b[idx[b]>=0]
        j=idx[keep]
        est=fit(c[j],v[keep],y[j])
        if not rep:
            check(np.allclose(est,list(ref.values()),atol=1.e-8),"effect replay "+next(iter(ref)))
        for k,w in zip(ref,est,strict=True):
            check(k not in out,"duplicate contrast")
            out[k]=float(w)
    for pair in ("main","full"):
        key="scan.return."+pair
        other="scan.other."+pair
        if key in out and other in out:
            out["return_gap."+pair]=out[key]-out[other]
    return out,taxa


def summarize(point,cube):
    check(np.isfinite(cube).all() and cube.shape[1]==len(point),"invalid bootstrap")
    # Keep full precision in all fits. Round the final stability summaries only.
    rows={}
    for (key,est),w in zip(point.items(),cube.T,strict=True):
        lo,middle,hi=[round(float(z),8) for z in np.quantile(w,[.025,.5,.975])]
        rows[key]=dict(ab=round(est,8),range=[lo,hi],median=middle,
                       negative=int((w<0).sum()),positive=int((w>0).sum()))
    return rows


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=e.OUT/"estimates.json"
    part=p.OUT/"estimates.json"
    for source,item in [(e,parent),(p,part)]:
        check(s.get(item)["code"]==sha(Path(source.__file__)),"refit source")
    start=time.monotonic()
    data=bundle(*f.input_data()[:5])
    point,count=draw(data,0)
    print("OBSERVED",len(point),count,round(time.monotonic()-start,1))
    cube=np.empty((DRAWS,len(point)))
    sizes=[]
    for rep in range(1,DRAWS+1):
        out,n=draw(data,rep)
        check(list(out)==list(point),"keys")
        cube[rep-1]=list(out.values())
        sizes.append(n)
        if rep in (1,10,50,DRAWS) or rep%200==0:
            print("RESAMPLE",rep,round(time.monotonic()-start,1))
    rows=summarize(point,cube)
    for k,v in rows.items():
        print(k,"%+.4f [%+.4f,%+.4f] %d"%(v["ab"],*v["range"],v["negative"]))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),partition=sha(part),
                    resampling=sha(Path(r.__file__)),draws=DRAWS,seed=SEED,statistics=rows,
                    taxa=[min(sizes),count,max(sizes)]))
    print("REFITS VERIFIED",sha(dest))


if __name__=="__main__":
    main()
