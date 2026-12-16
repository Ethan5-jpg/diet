"""Disentangle fibre and ultra-processed food proxies in the paired cohort.

Learn both microbiome scores on identical diary donors. Also constrain each
score in training against body size or the other recorded dietary variables.
Test each exposure given the other one, and fit both mediators simultaneously.
The shared contrast and the independent axes are exploratory. The original
serum profile was optimized externally for the fibre-related gut score.
    python -B profiles/serum_specificity.py
"""
import os
from pathlib import Path
import sweep as s
import serum_forward as m
import serum_sensitivity as a
import serum_foods as foods
import fiber_sites as sites
import resampling as r
import sharing
import numpy as np
import pandas as pd
from inventory import FAM, WORK, sha, check, write
from scores import EPS, confounders
from paths import clipped, zscore, adjusted, orthogonal

OUT=WORK/"serum_specificity"
MODES=("basic","conditioned","combined")
TAGS=("fiber","upf")


def training(t,parts):
    d,q,_,_,_,family,taxa,_,_,fit=parts
    take=fit&d[r.NAMES].notna().all(axis=1)
    for k in s.BODY:
        take &= m.a.before(d,d["base_"+k+"_date"],"stool")&d["base_"+k].gt(0)
    u=d.loc[take]
    check(len(u)>500 and not set(family.loc[u.index])&set(t[FAM]),"diet families")
    ctrl=u[["base_"+k if k in s.BODY else k for k in r.NAMES]].to_numpy(float)
    ab,names=s.abundance(d)
    new,ix=m.stool(t,taxa)
    check(taxa==names and ix.equals(t.index) and tuple(r.X)==TAGS,"stool alignment")
    logs=np.ascontiguousarray(np.log(np.vstack([ab[take],new])+EPS).T)
    obs=np.ascontiguousarray((ab[take]>0).T,dtype=np.float32)
    c=confounders(u,np.ones(len(u),bool))
    z,count=r.ridge(logs,obs,c,u[r.X].to_numpy(float),np.arange(len(u)),len(u)+np.arange(len(t)),ctrl)
    return z,dict(train=len(u),taxa=count,control=r.NAMES,
                  ref=float(np.corrcoef(z[:,0,0],t.micro)[0,1]))


def prepare():
    t,_,_,parts=m.locked()
    v=a.enrich(t.loc[m.selected(t)]).dropna(subset=a.SIZE)
    z,_,stamp=foods.prepare(v,parts)
    check(stamp==s.get(foods.OUT/"estimates.json")["model"],"food models")
    h,meta=training(v,parts)
    return v,z,h,meta


def axes(z):
    x=zscore(clipped(z))
    # Score differences are oriented toward high fibre and low UPF.
    return zscore(np.column_stack([x[:,0]-x[:,1],x[:,0]+x[:,1]]))


def partial(c,z):
    q=orthogonal(c)
    a=z-q@(q.T@z)
    return float(np.corrcoef(a.T)[0,1])


def pair(c,x,z,y,g):
    a1,b1,ab,p,d,direct,total=sites.parallel(c,x,z,y[:,None],g)
    terms=[dict(a=float(a1[i]),b=float(b1[i,0]),ab=float(ab[i,0]),
                p=float(p[i,0]),se=float(np.linalg.norm(d[i,:,0]))) for i in range(z.shape[1])]
    return dict(terms=terms,direct=float(direct[0]),total=float(total[0]),
                combined=float(ab.sum()),se=float(np.linalg.norm(d.sum(axis=0))))


def fit(x,w,u,y,c,g):
    out={}
    h=zscore(clipped(u))
    e=axes(x)
    x=zscore(clipped(x))
    w=zscore(clipped(w))
    for key,j,exposure,control in (("fiber",0,x[:,0],x[:,1]),("upf",1,x[:,1],x[:,0]),
                                    ("plant",0,w,x[:,1])):
        adj=np.column_stack([c,control])
        out[key]=pair(adj,exposure,h,y,g)
        out[key+"_single"]=pair(adj,exposure,h[:,[j]],y,g)
    z=axes(u)
    for j,label in enumerate(("shared","sum")):
        out[label]=pair(np.column_stack([c,e[:,1-j]]),e[:,j],z,y,g)
    return out


def checks(t,z,scores):
    g,fam=pd.factorize(t[FAM])
    check(len(fam)>=m.MIN and scores.shape==(len(t),2,len(sharing.CORE)),"paired panel")
    x=z[["full_fiber","full_upf"]].to_numpy(float)
    plant=z.plant_fiber.to_numpy(float)
    y=m.scaled(t[["serum0","serum1"]].to_numpy(float))
    design=a.designs(t)
    c=design["basic"]
    d=dict(basic=c,conditioned=np.column_stack([c,y[:,0]]),combined=design["combined"])
    rows={}
    diagnostics={}
    for j,key in enumerate(sharing.CORE):
        u=scores[:,:,j]
        diagnostics[key]=[partial(c,zscore(clipped(v))) for v in (x,u)]
        for mode in MODES:
            rows[key+"."+mode]=fit(x,plant,u,y[:,1],d[mode],g)
    terms=[k for page in rows.values() for record in page.values() for k in record["terms"]]
    for v,p,q in zip(terms,adjusted([r["p"] for r in terms]),
                     adjusted([r["p"] for r in terms],"bh"),strict=True):
        v.update(holm=float(p),q=float(q))
    return rows,diagnostics


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=foods.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(foods.__file__)),"food source")
    v,z,h,meta=prepare()
    rows,diagnostics=checks(v,z,h)
    print("SCORES",len(v),v[FAM].nunique(),meta)
    for k,w in diagnostics.items():
        print("PARTIAL",k,np.round(w,6))
    for k,row in rows.items():
        for name in ("fiber","upf","plant","shared"):
            terms=row[name]["terms"]
            single=row.get(name+"_single",{}).get("terms",[])
            print(k,name,*[np.round([v[z] for z in ("a","b","ab","p","holm")],6).tolist()
                           for v in terms+single])
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),n=len(v),meta=meta,
                    resampling=sha(Path(r.__file__)),parallel=sha(Path(sites.__file__)),
                    rows=rows,diagnostics=diagnostics))
    print("SERUM SPECIFICITY VERIFIED",sha(dest))


if __name__=="__main__":
    main()
