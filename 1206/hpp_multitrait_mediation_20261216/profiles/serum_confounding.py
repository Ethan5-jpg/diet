"""How much residual association would remove a fitted path coefficient?

Parameterize a hypothetical scalar factor U by its successive partial
correlations with X, M and Y, adding each previous variable to the control
set. Apply the regression omitted-variable identity to both slopes (see
Cinelli & Hazlett, JRSS B 2020, doi:10.1111/rssb.12348 and Zhang & Ding,
arXiv:2205.08030). Verify the entire
calculation against the observed first serum score. The first draw can be
post-exposure and is only an empirical comparator, not a known confounder.

Report the equal-strength partial R-squared needed to zero each point
coefficient. For a grid of caps on all three partial R-squared values, bound
the product using the extreme coefficient pairs. These are algebraic
sensitivity ranges for fitted slopes, not confidence intervals. Separately
bootstrap held-out families with fixed discovery directions.
    python -B profiles/serum_confounding.py
"""
import os
from pathlib import Path
import sweep as s
import serum_intervention as iv
import serum_intervals as b
import serum_forward as m
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from paths import clipped, zscore

OUT=WORK/"serum_confounding"
SEED=105681
DRAWS=4999
PERCENT=(5,10,15,20,25,30)


def residuals(c,x,u,y):
    v,m,z=b.residual(c,np.column_stack([x,u,y])).T
    alpha=v@m/(v@v)
    e=m-alpha*v
    beta=e@z/(e@e)
    f=z-v*(v@z/(v@v))-beta*e
    sd=np.linalg.norm(np.column_stack([v,e,f]),axis=0)
    check(sd.min()>1.e-9,"nondegenerate")
    return np.array([alpha,beta]),sd[1:]/sd[:-1],np.column_stack([v,e,f])/sd


def factor(c,axes,w):
    # Parameterize correlations in sequence, removing each shared component.
    h=b.residual(c,w)
    ans=[]
    for v in axes.T:
        ans.append(v@h/np.linalg.norm(h))
        h=h-v*(v@h)
    return np.array(ans)


def shift(coef,scale,corr):
    check(len(corr)==3 and (np.abs(corr)<1.).all(),"partial correlations")
    return coef-scale*corr[:-1]*corr[1:]/np.sqrt(1.-corr[:-1]**2)


def tipping(coef,scale):
    f=np.abs(coef/scale)
    return 2.*f/(np.sqrt(f**2+4.)+f)


def bounds(coef,scale,cap):
    check(0.<=cap<1.,"partial variance cap")
    bias=scale*(cap/np.sqrt(1.-cap))
    corners=np.outer(coef[0]+np.array([-1.,1.])*bias[0],coef[1]+np.array([-1.,1.])*bias[1])
    return float(corners.min()),float(corners.max())


def table(c,v):
    x,u=zscore(clipped(v[:,:2])).T
    l,y=m.scaled(v[:,2:]).T
    row={}
    base,scale,axes=residuals(c,x,u,y)
    observed=factor(c,axes,l)
    row.update({"earlier_"+k:r for k,r in zip(("x","m","y"),observed**2,strict=True)})
    changed=shift(base,scale,observed)
    for tag,d in (("level",c),("adjusted",np.column_stack([c,l]))):
        coef,units,_=residuals(d,x,u,y)
        if tag=="adjusted":
            check(np.allclose(changed,coef),"omitted prior identity")
        a1,b1=tipping(coef,units)
        terms=dict(a=coef[0],b=coef[1],path=np.prod(coef),tip_a=a1,tip_b=b1,tip_path=min(a1,b1))
        for pc in PERCENT:
            lo,hi=bounds(coef,units,pc/100.)
            terms["low"+str(pc)]=lo
            terms["high"+str(pc)]=hi
        row.update({tag+"."+k:w for k,w in terms.items()})
    return row


def run(c,v,g,draws=DRAWS):
    rng=np.random.default_rng(SEED)
    sample=b.resampler(g)
    point=table(c,v)
    ref=b.effects(c,v)
    check(np.isclose(ref["follow"],point["level.path"]) and
          np.isclose(ref["conditioned"],point["adjusted.path"]),"path identities")
    cube=np.empty((draws,len(point)))
    for j in range(draws):
        i=sample(rng)
        cube[j]=list(table(c[i],v[i]).values())
    return b.summary(point,cube)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=iv.OUT/"estimates.json"
    old=s.get(parent)
    check(old["code"]==sha(Path(iv.__file__)),"strict references")
    q=m.locked()[0]
    t=iv.a.enrich(q.loc[iv.strict(q)]).dropna(subset=iv.a.SIZE)
    g,f=pd.factorize(t[FAM])
    v=t[["x_predicted","micro","serum0","serum1"]].to_numpy(float)
    rows={}
    print("STRICT",len(t),len(f))
    for spec in ("scheduled","size"):
        stats=run(iv.design(t,spec),v,g)
        rows[spec]=stats
        check(np.isclose(stats["adjusted.path"]["value"],
                         old["models"][spec]["stats"]["stool_alone"]["value"]),"prior check")
        for k,r in stats.items():
            if k.startswith("earlier") or ".tip_" in k or k.endswith(".path"):
                print(spec,k,round(r["value"],6),np.round(r["limits"],6))
        for tag in ("level","adjusted"):
            for side in ("low","high"):
                print(spec,tag,side,np.round([stats[tag+"."+side+str(j)]["value"] for j in PERCENT],6))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),n=len(t),nf=len(f),rows=rows,
                    percent=PERCENT,draws=DRAWS,seed=SEED))
    print("SERUM CONFOUNDING VERIFIED",sha(dest))


if __name__=="__main__":
    main()
