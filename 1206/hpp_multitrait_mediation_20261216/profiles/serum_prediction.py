"""Out-of-family prediction of measured serum scores and their paired differences.

Use untrimmed held-out scores with fixed development weights. Delete one
whole evaluation family at a time. During the bootstrap delete every copy
of that family from each fit before scoring any of its members. Estimate
paired increments in predictive R-squared and absolute-error reduction.
    python -B profiles/serum_prediction.py
"""
from pathlib import Path
import os
import sweep as s
import serum_forward as m
import serum_sensitivity as a
import serum_intervals as b
import serum_intervention as inter
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, write, sha

OUT=WORK/"serum_prediction"
DRAWS=2999
SEED=841763


def direct(c,y,g,w,ix):
    fit=(g!=g[ix[0]])&(w>0)
    sw=np.sqrt(w[fit])[:,None]
    beta=np.linalg.lstsq(c[fit]*sw,y[fit]*sw,rcond=1.e-10)[0]
    return y[ix]-c[ix]@beta


def deleted(c,y,g,count,blocks):
    """Weighted PRESS residuals with exact refits for rank-changing deletions."""
    w=count[g].astype(float)
    sw=np.sqrt(w)[:,None]
    inverse=np.linalg.pinv(sw*c,rcond=1.e-10)
    r=y-c@(inverse@(sw*y))
    diagonal=1.-np.sum(c*inverse.T*sw,axis=1)
    bad=diagonal<=1.e-7
    out=r/np.where(bad,1.,diagonal)[:,None]
    for ix in blocks:
        if not w[ix[0]]:
            continue
        h=(sw[ix]*c[ix])@inverse[:,ix]
        k=np.eye(len(ix))-h
        out[ix]=np.linalg.solve(k,r[ix]) if np.linalg.eigvalsh(k).min()>1.e-7 else direct(c,y,g,w,ix)
    for i in np.flatnonzero(bad&(w>0)):
        ix=np.flatnonzero(g==g[i])
        out[ix]=direct(c,y,g,w,ix)
    return out


def accuracy(y,e,w):
    sse=w@(e**2)
    sy=w@((y-(w@y)/w.sum())**2)
    check((sy>1.e-8).all(),"serum variance")
    return 100*(1.-sse/sy),w@np.abs(e)/w.sum()


def trial(c,v,g,blocks,count):
    x,u,l,y=v.T
    base=np.column_stack([c,x])
    out={}
    for h,data,labels in [
        (base,np.column_stack([l,y,y-l]),("prior","follow","change")),
        (np.column_stack([base,l]),y[:,None],("conditional",))]:
        before=deleted(h,data,g,count,blocks)
        after=deleted(np.column_stack([h,u]),data,g,count,blocks)
        r0,a0=accuracy(data,before,count[g])
        r1,a1=accuracy(data,after,count[g])
        for j,label in enumerate(labels):
            out[label+".before"]=r0[j]
            out[label+".after"]=r1[j]
            out[label+".gain"]=r1[j]-r0[j]
            out[label+".mae_saved"]=a0[j]-a1[j]
    return out


def evaluate(t,model,draws=DRAWS):
    g,groups=pd.factorize(t[FAM])
    blocks=[np.flatnonzero(g==k) for k in np.flatnonzero(np.bincount(g)>1)]
    # No covariate requiring information after stool.
    c=inter.design(t,"survey")
    if model!="basic":
        c=np.column_stack([c,a.habits(t),t[a.SIZE].to_numpy(float)])
    v=t[["x_predicted","micro","serum0","serum1"]].to_numpy(float)
    n=len(groups)
    point=trial(c,v,g,blocks,np.ones(n))
    rng=np.random.default_rng(SEED)
    cube=np.empty((draws,len(point)))
    for j in range(draws):
        count=np.bincount(rng.integers(n,size=n),minlength=n)
        cube[j]=list(trial(c,v,g,blocks,count).values())
    return b.summary(point,cube)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=inter.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(inter.__file__)),"strict time order")
    t=m.locked()[0]
    u=a.enrich(t.loc[inter.strict(t)]).dropna(subset=a.SIZE)
    print("PREDICTION",len(u),u[FAM].nunique())
    results={}
    for model in ("basic","extended"):
        row=evaluate(u,model)
        results[model]=row
        for key in ("prior","follow","conditional","change"):
            r=row[key+".gain"]
            print(model,key,*(round(row[key+"."+k]["value"],5) for k in ("before","after","gain")),
                  np.round(r["limits"],5),r["positive"],round(row[key+".mae_saved"]["value"],6))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),n=len(u),nf=int(u[FAM].nunique()),
                    models=results,seed=SEED,draws=DRAWS))
    print("SERUM PREDICTION VERIFIED",sha(dest))


if __name__=="__main__":
    main()
