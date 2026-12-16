"""Directly test effect modification by earlier reported dietary change.

This question arose from sensitivity analyses. Fit the two slopes and their
difference on pooled scales with family sandwich inference. No significance
comparison between separate strata. Refit both equations in each draw.
    python -B profiles/serum_history.py
"""
from pathlib import Path
import os
import sweep as s
import serum_sensitivity as a
import serum_intervals as b
import serum_forward as m
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from paths import adjusted, clipped, zscore, grouped
from scipy.stats import t as student

OUT=WORK/"serum_history"
DRAWS=4999
SEED=775630
TERMS=("prior","follow","conditioned","change")


def slopes(c,y,x):
    # The final two columns encode separate slopes for the two groups.
    d=np.column_stack([c,x])
    p=np.linalg.pinv(d,rcond=1.e-10)
    beta=p@y
    dev=y-d@beta
    return beta[-2:],p[-2:].T*dev[:,None],d.shape[1]


def equations(c,x,u,y,d,g=None):
    label=np.column_stack([1.-d,d])
    a,ua,ka=slopes(c,u,label*x[:,None])
    b,ub,kb=slopes(np.column_stack([c,label*x[:,None]]),y,label*u[:,None])
    effect=a*b
    if g is None:
        return effect[1]-effect[0]
    nf=int(g.max())+1
    def cluster(r,k):
        return grouped(r,g,nf)*np.sqrt((len(g)-1.)/(len(g)-k)*nf/(nf-1.))
    ma,mb=cluster(ua,ka),cluster(ub,kb)
    def summarize(beta,score):
        gap=float(beta[1]-beta[0])
        se=np.linalg.norm(score[:,1]-score[:,0])
        return dict(values=beta.tolist(),gap=gap,se=float(se),
                    p=float(2*student.sf(abs(gap)/max(1.e-12,se),nf-1)))
    return dict(a=summarize(a,ma),b=summarize(b,mb),ab=summarize(effect,ma*b+mb*a))


def evaluate(c,v,d,g=None):
    x,u=zscore(clipped(v[:,:2])).T
    y=m.scaled(v[:,2:])
    c=np.column_stack([c,d])
    extra=np.column_stack([c,y[:,0],y[:,0]*d])
    values=[(c,y[:,0]),(c,y[:,1]),(extra,y[:,1]),(c,y[:,1]-y[:,0])]
    return {k:equations(h,x,u,w,d,g) for k,(h,w) in zip(TERMS,values,strict=True)}


def compare(t,which="other",model="basic",draws=0):
    k=m.co.WEEKLY if which=="weekly" else m.co.STABLE
    allowed={"other":[0,2],"any":[0,1,2],"weekly":[1,2,3,4]}[which]
    u=t.loc[t[k].isin(allowed)]
    d=u[k].ne(allowed[0]).to_numpy(float)
    g,fam=pd.factorize(u[FAM])
    n=np.bincount(d.astype(int))
    out=dict(n=n.tolist(),nf=len(fam))
    if len(n)!=2 or n.min()<40:
        return out
    c=a.designs(u)[model]
    v=u[["x_predicted","micro","serum0","serum1"]].to_numpy(float)
    out["tests"]=r=evaluate(c,v,d,g)
    if draws:
        rng=np.random.default_rng(SEED)
        sample=b.resampler(g)
        cube=np.empty((draws,len(TERMS)))
        for i in range(draws):
            ix=sample(rng)
            cube[i]=list(evaluate(c[ix],v[ix],d[ix]).values())
        out["uncertainty"]=b.summary({k:r[k]["ab"]["gap"] for k in TERMS},cube)
    return out


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=a.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(a.__file__)),"sensitivity grid")
    t=m.locked()[0]
    v=a.enrich(t.loc[m.selected(t)]).dropna(subset=a.SIZE)
    panels={k+"_"+h:compare(v,k,h,DRAWS if k=="other" and h=="basic" else 0)
            for k in ("other","any","weekly") for h in ("basic","combined")}
    terms=[w["ab"] for r in panels.values() for k,w in r.get("tests",{}).items() if k in m.TESTS]
    for r,h in zip(terms,adjusted([x["p"] for x in terms],size=3*len(panels))):
        r["holm"]=float(h)
    for k,panel in panels.items():
        if "tests" not in panel:
            print(k,"small groups")
            continue
        print("HISTORY",k,panel["n"],panel["nf"])
        for tag,z in panel["tests"].items():
            r=z["ab"]
            print(tag,np.round(z["a"]["values"],5),np.round(z["b"]["values"],5),
                  np.round(r["values"],5),*(round(v,6) for v in (r["gap"],r["p"],r.get("holm",1.))),
                  np.round(panel.get("uncertainty",{}).get(tag,{}).get("limits",[]),6))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),panels=panels,seed=SEED,draws=DRAWS))
    print("SERUM HISTORY VERIFIED",sha(dest))


if __name__=="__main__":
    main()
