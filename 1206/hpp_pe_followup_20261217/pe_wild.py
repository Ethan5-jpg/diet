"""Restricted wild family bootstrap t tests on selected PE models.

Re-estimate coefficients and household sandwich standard errors in every
null draw. Share the same signs across designs and years for each family.
Keep PE and each of its five molecules. The reference maximum addresses
only this specified grid of comparisons.
"""
import pe_core as p
import pe_cooked as ck
import pe_stats as st
import pe_preparation as prep
import pe_lipids as lip
import numpy as np
import pandas as pd
from inventory import check

SEED=143008
DRAWS=19999


def studentize(y,q,w,groups,factor):
    """All columns share covariates, target column residual w and clusters."""
    scale=w@w
    beta=w@y/scale
    residual=y-q@(q.T@y)-w[:,None]*beta
    inf=groups@(w[:,None]*residual)/scale
    return beta/(np.linalg.norm(inf,axis=0)*factor)


def run(c,x,d,z,y,g,weights):
    u,h,t=st.design(c,x,d,z)
    q=p.orthogonal(np.c_[u,h])
    w=t[:,0]-q@(q.T@t[:,0])
    k=q.shape[1]+1
    n=len(x)
    nf=g.max()+1
    groups=np.eye(nf)[g].T
    f=np.sqrt(nf/(nf-1.)*(n-1.)/(n-k))
    a=st.single(c,x,d,z,y,g)[0]["gap"]
    observed=a["beta"]/a["se"]
    check(np.isclose(observed,studentize(y[:,None],q,w,groups,f)[0]),"observed t")
    null=y-q@(q.T@y)
    draws=[]
    for i in range(0,len(weights),384):
        b=null[:,None]*weights[i:i+384,g].T
        draws.append(studentize(b,q,w,groups,f))
    samples=np.abs(np.concatenate(draws))
    check(np.isfinite(samples).all(),"bootstrap support")
    a["t"]=float(observed)
    a["wild"]=float((1+np.sum(samples>=abs(observed)-1.e-10))/(len(weights)+1))
    return a,samples


def main():
    p.prepare()
    anchors=p.result("pe_hot_markers")["rows"]
    p.result("pe_sensitivity")
    r=p.cohort()
    table=prep.attach(r)[0]
    foods=dict(plant=r.t.x_predicted.to_numpy(float),form=np.log1p(ck.codes(r.t)[ck.COOK]),
        veg=table["full"].all_fiber.to_numpy(float),item=table["full"].hot_weight.to_numpy(float),
        union=table["union"].hot_weight.to_numpy(float))
    targets={k:v for k,v in lip.panels(r).items() if k=="PE" or k.startswith("pe_")}
    axes={"triad":r.a.raw[r.sel,3],"rectale":np.log1p(r.raw[r.sel,2]/.0001)}
    signs=2*np.random.default_rng(SEED).integers(0,2,size=(DRAWS,r.nf),dtype=np.int8)-1
    bound=np.zeros(DRAWS)
    out={}
    for key,w in foods.items():
        for trait,v in targets.items():
            ok=np.isfinite(w)&np.isfinite(v).all(1)
            y=p.scaled(v[ok])
            x=p.io.dosage(w[ok])
            d=r.d[ok]
            g,fam=pd.factorize(r.g[ok])
            weight=signs[:,fam]
            for clock in ("change","conditioned"):
                c=p.precov(r.c[ok],d,y,clock)
                target=p.series(y)[clock]
                for name,a in axes.items():
                    row,stats=run(c,x,d,p.io.dosage(a[ok]),target,g,weight)
                    k=".".join((key,trait,clock))
                    if k in anchors:
                        check(np.isclose(row["beta"],anchors[k][name]["beta"]),"effect identity")
                    bound=np.maximum(stats,bound)
                    out[k+"."+name]=row
        print("FINISH",key,len(out),flush=True)
    check(len(out)==120,"wild tests")
    h=p.adjusted([v["wild"] for v in out.values()])
    for (k,v),a in zip(out.items(),h,strict=True):
        v["holm_wild"]=float(a)
        v["max_wild"]=float((1+np.sum(bound>=abs(v["t"])-1.e-10))/(DRAWS+1))
        if ".PE." in k or min(v["max_wild"],a)<.1:
            print("WILD",k,p.nums(v["beta"],v["p"],v["wild"],v["max_wild"],a))
    print("HITS",*[sum(v[k]<.05 for v in out.values()) for k in ("wild","max_wild","holm_wild")])
    p.write(__file__,dict(rows=out,seed=SEED,draws=DRAWS),["pe_hot_markers","pe_sensitivity"])


if __name__=="__main__":
    main()
