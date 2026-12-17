"""Does a richer pre-stool molecular panel explain the later profile path?

Use original discovery weights and assay-specific clipping, without clipping
the sum again. This makes the TAG, fatty acid and remaining contributions
add exactly to the serum score. Compare adjusting for its early total, all
three early components, and additionally five or ten PCA axes of the first
draw. Axes are learned solely on development assays. Later values are never
used as predictors. Use both versions of the stool path, with early blood
adjustment in the outcome equation or in both equations. Estimates are
in units of the whole score, not individual analyte concentrations.
    python -B profiles/serum_prior_panel.py
"""
from pathlib import Path
import os
import sweep as s
import serum_forward as m
import serum_species as sp
import serum_intervals as b
import serum_halves as halves
import serum_intervention as iv
import numpy as np
import pandas as pd
from inventory import WORK, FAM, check, sha, write
from paths import clipped, zscore

OUT=WORK/"serum_prior_panel"
DRAWS=4999
SEED=106760
NAMES=(*sp.CLASSES,"sum")
MODES=("none","total","class","pc5","pc10")


def axes(train,test,k=10):
    check(np.isfinite(train).all() and np.isfinite(test).all() and
          train.shape[1]==test.shape[1] and k<train.shape[1],"PCA dimensions")
    mu=train.mean(0)
    w=train-mu
    eig,q=np.linalg.eigh(w.T@w)
    check(eig[-k]>1.e-8,"PCA support")
    basis=q[:,::-1][:,:k]
    check(np.allclose(basis.T@basis,np.eye(k)),"PCA span")
    return (test-mu)@basis,(np.cumsum(eig[::-1])/eig.sum())[:k]


def prepare():
    t,waves,_,parts=m.locked()
    d,_,_,_,_,fam,_,_,spec,fit=parts
    v=iv.a.enrich(t.loc[iv.strict(t)]).dropna(subset=iv.a.SIZE)
    recipe=spec[("lipid","fiber")]
    cols,limits=recipe[:2]
    dev=s.training_panel(d.loc[d.role.eq("discovery")]).loc[d.index[fit],cols]
    check(not set(fam.loc[dev.index])&set(v[FAM]),"discovery")
    train,cov=s.scale_apply(dev.to_numpy(float),limits)
    test,_=s.scale_apply(waves[0].loc[v.index,cols].to_numpy(float),limits)
    train=train[cov>=s.MIN_FRACTION]
    pc,shares=axes(train,test)
    _,by,parts,_=sp.class_parts([w.loc[v.index] for w in waves],recipe)
    y=parts@by
    check(np.allclose(y.sum(2),v[["serum0","serum1"]]),"assay sum")
    meta=dict(training=len(train),classes=by.sum(0).tolist(),pca=shares.tolist())
    return v,y,pc,meta


def estimates(c,z,y,pc):
    x,u=zscore(clipped(z)).T
    sd=y[:,1,:].sum(1).std(ddof=1)
    check(sd>1.e-10,"serum scale")
    all_y=np.concatenate([y,y.sum(axis=2,keepdims=True)],axis=2)/sd
    prior,later=all_y[:,0],all_y[:,1]
    a=b.path(*b.residual(c,np.column_stack([x,u,later[:,-1]])).T)[0]
    designs=(c,np.column_stack([c,prior[:,-1]]),np.column_stack([c,prior[:,:3]]),
             np.column_stack([c,prior[:,:3],pc[:,:5]]),np.column_stack([c,prior[:,:3],pc[:,:10]]))
    out={}
    for mode,ctrl in zip(MODES,designs,strict=True):
        r=b.residual(ctrl,np.column_stack([x,u,later]))
        a1,beta,ab,_=b.path(r[:,0],r[:,1],r[:,2:])
        outcome=a*beta
        check(np.isclose(outcome[:-1].sum(),outcome[-1]) and
              np.isclose(ab[:-1].sum(),ab[-1]),"additive partition")
        for key,values in (("outcome",outcome),("both",ab)):
            for name,value in zip(NAMES,values,strict=True):
                out[mode+"."+key+"."+name]=value
        out[mode+".a"]=a1
        out[mode+".b"]=beta[-1]
    for key in ("outcome","both"):
        label="."+key+".sum"
        out["pc10_minus_total."+key]=out["pc10"+label]-out["total"+label]
    return out


def run(c,z,y,pc,g,draws=DRAWS):
    sample=b.resampler(g)
    rng=np.random.default_rng(SEED)
    pt=estimates(c,z,y,pc)
    cube=np.empty((draws,len(pt)))
    for j in range(draws):
        i=sample(rng)
        cube[j]=list(estimates(c[i],z[i],y[i],pc[i]).values())
    return b.summary(pt,cube)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=halves.OUT/"estimates.json"
    other=sp.OUT/"estimates.json"
    old=s.get(parent)
    check(old["code"]==sha(Path(halves.__file__)) and s.get(other)["code"]==sha(Path(sp.__file__)),
          "class definitions")
    v,y,pc,meta=prepare()
    z=v[["x_predicted","micro"]].to_numpy(float)
    g,f=pd.factorize(v[FAM])
    check(len(g)==old["n"] and len(f)==old["nf"],"participants")
    print("PRIOR",len(g),len(f),meta["training"],meta["classes"],np.round(meta["pca"],5))
    rows={}
    for key in ("scheduled","size"):
        stats=run(iv.design(v,key),z,y,pc,g)
        rows[key]=stats
        for name,prior in (("none.outcome.sum","follow"),("total.outcome.sum","uncorrected")):
            check(np.isclose(stats[name]["value"],old["rows"][key]["boot"][prior]["value"]),
                  "untrimmed reference")
        for name,r in stats.items():
            if name.endswith(".sum") or name.startswith("pc10_minus_total") or (
                key=="scheduled" and name.startswith(("none.outcome","total.outcome","pc10.outcome"))):
                print(key,name,round(r["value"],6),np.round(r["limits"],6))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),species=sha(other),
                    n=len(g),nf=len(f),rows=rows,meta=meta,seed=SEED,draws=DRAWS))
    print("SERUM PRIOR PANEL VERIFIED",sha(dest))


if __name__=="__main__":
    main()
