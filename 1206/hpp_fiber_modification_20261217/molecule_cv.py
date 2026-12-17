"""Does a molecular signal persist when the search is repeated inside folds?

For each time contrast and family split, train-only normalization and
ranking of marker-molecule products. Select one of the three times all
eligible molecules by the absolute restricted cluster score. Fit identical
regularized main-effect models, then one product correction. Evaluate on
excluded families. Pool only paired losses in training-scale units. Separately
show the post-selected fixed LysoPE product and its frequency of selection.
Neither is a new cohort. Test loss intervals are conditional on the fits.
"""
import study_io as io
import panels as pa
import locked_cv as cv
import lysope_detail as ld
import numpy as np
import pandas as pd
from paths import orthogonal
from inventory import FAM,check

SEEDS=(271061,133902,771018,510451,658512,392755,441103,682191,914231,457331)
CLOCKS=("follow","conditioned","change")
TARGET=("three",ld.FIELD)


def fold_model(c,x,z,y,g,tr):
    # A score from the restricted model on training families drives ranking.
    design=np.c_[c,x,z]
    product=x*z
    q=orthogonal(np.c_[np.ones(int(tr.sum())),design[tr]])
    r=product[tr]-q@(q.T@product[tr])
    residual=y[tr]-q@(q.T@y[tr])
    u=np.bincount(g[tr],weights=r*residual)
    stat=abs(u.sum())/max(np.linalg.norm(u),1.e-10)
    # Same regularized comparator for each outcome/marker pair.
    design=cv.scale(design,tr,False)
    mu=y[tr].mean()
    pred=mu+design@cv.solve(design,y-mu,tr,.1)
    centered=product-product[tr].mean()
    v=centered-design@cv.solve(design,centered,tr,.05)
    v=cv.scale(v[:,None],tr)
    update=v@cv.solve(v,y-pred,tr,.35)
    return float(stat),pred[~tr],update[~tr]


def candidate(c,x,z,pair,g,tr):
    # Only observed pairs enter a training regression. Limits shared across waves.
    use=np.isfinite(pair).all(1)
    fit=tr&use
    if len(np.unique(g[fit]))<45 or pair[fit].std(0).min()<1.e-10:
        return None
    yy=np.clip(pair[use],*np.quantile(pair[fit],[.01,.99]))
    it=tr[use]
    sd=yy[it,1].std(ddof=1)
    if min(yy[it].std(0))<1.e-10:
        return None
    yy=(yy-yy[it].mean(0))/sd
    cov=c[use]
    res={}
    for key,a,y in (("follow",cov,yy[:,1]),("conditioned",np.c_[cov,yy[:,0]],yy[:,1]),
                    ("change",cov,yy[:,1]-yy[:,0])):
        s,pred,delta=fold_model(a,x[use],z[use],y,g[use],it)
        score=y[~it]-pred
        errors=np.c_[score**2,score**2-(score-delta)**2]
        res[key]=(s,~tr&use,errors)
    return res


def summarize(v,group,folds):
    nf=int(group.max())+1
    costs=v[:,:,0].sum(0)
    gains=v[:,:,1].sum(0)
    family=np.zeros((nf,2))
    np.add.at(family,group,np.c_[costs,gains])
    rng=np.random.default_rng(833560)
    draws=rng.multinomial(nf,np.full(nf,1./nf),size=4999)@family
    ratio=100*draws[:,1]/draws[:,0]
    return dict(gain_percent=float(100*gains.sum()/costs.sum()),
                interval=np.quantile(ratio,[.025,.975]).tolist(),
                by_seed=(100*v[:,:,1].sum(1)/v[:,:,0].sum(1)).tolist(),
                positive_folds=int(sum(val>0 for val in folds)),folds=len(folds),
                scored=int((v[:,:,0]>0).sum()))


def run(a,t,waves):
    g=a.groups
    # Recompute clinical scaling in training. No test labels in the search.
    raw=np.c_[pa.sf.covariates(t)[:,1:],pa.risk.habits(t),t[pa.risk.SIZE]]
    pairs={k:np.column_stack([w.loc[t.index,k].to_numpy(float) for w in waves]) for k in waves[0]}
    names=("fixed","train_best","train_triad")
    errors={k:{name:np.zeros((len(SEEDS),len(g),2)) for name in names} for k in CLOCKS}
    gains={k:{name:[] for name in names} for k in CLOCKS}
    chosen={k:{name:[] for name in names} for k in CLOCKS}
    for b,seed in enumerate(SEEDS):
        fold=cv.folds(g,seed)
        for j in range(cv.FOLDS):
            tr=fold!=j
            c=cv.scale(raw,tr)
            x,*markers=cv.scale(a.raw,tr).T
            pool={k:{} for k in CLOCKS}
            for key,m in zip(io.MARKERS,markers,strict=True):
                for trait,pair in pairs.items():
                    result=candidate(c,x,m,pair,g,tr)
                    if result is not None:
                        for kind,r in result.items():
                            pool[kind][(key,trait)]=r
            for k,terms in pool.items():
                targets=(TARGET,max(terms,key=lambda s:terms[s][0]),
                         max((v for v in terms if v[0]=="three"),key=lambda s:terms[s][0]))
                for label,goal in zip(names,targets,strict=True):
                    score,filter_,loss=terms[goal]
                    check(not (tr&filter_).any(),"no training labels")
                    chosen[k][label].append(goal)
                    errors[k][label][b,filter_]=loss
                    gains[k][label].append(loss[:,1].sum())
        print("SPLIT",b+1,flush=True)
    out={}
    for k,page in errors.items():
        for label,v in page.items():
            r=summarize(v,g,gains[k][label])
            seq=chosen[k][label]
            r.update(target=sum(z==TARGET for z in seq),distinct=len(set(seq)))
            out[k+"."+label]=r
    return out


def main():
    io.preflight()
    io.result("lysope_detail")
    a,t,(_,w,_,_),_=pa.serum()
    out=run(a,t,w)
    for k,r in out.items():
        print(k,r["target"],r["distinct"],r["scored"],r["positive_folds"],
              *[round(v,4) for v in (r["gain_percent"],*r["interval"])])
    io.save(__file__,dict(seeds=SEEDS,folds=cv.FOLDS,results=out),
            ["panels.py","interaction_stats.py","lysope_detail.py","dxa_timing.py","locked_cv.py"],
            ["lysope_detail"])


if __name__=="__main__":
    main()
