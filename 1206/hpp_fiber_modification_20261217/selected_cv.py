"""Whole-family validation of selected, fixed interaction contrasts.

Use the same participants in four timing comparisons. Train each nuisance
fit and product correction on other families. Compare prediction error for
a fixed additive fit with and without an orthogonalized interaction update.
The selected models and endpoints were seen earlier. The exercise tests
stability conditional on selection, not replication in an untouched cohort.
"""
import study_io as io
import panels as pa
import class_shift as cs
import trajectory as tj
import locked_cv as cv
import dxa_regions as reg
import numpy as np
import pandas as pd
from inventory import check,FAM

SEEDS=(57131,44231,17317,12713,81211,26711,15173,18253,78121,52183)
DRAWS=3999


def data():
    a,t,(_,waves,_,parts),ab=pa.serum()
    yield "serum_pc",a.groups,a.controls["basic"],a.raw[:,:1],ab,t[["serum0","serum1"]].to_numpy(float)
    y=cs.panels(t,waves,parts[-2][("lipid","fiber")])[0]["pe"]
    good,d=cs.restrict(t)
    sel=good&np.isfinite(y).all(1)
    yield "pe_history",pd.factorize(a.groups[sel])[0],a.controls["full"][sel],np.c_[a.raw[:,[0,3]],d][sel],None,y[sel]
    u,cal,_,_=tj.roster()
    cov=np.c_[pa.sf.covariates(u),(u.y1-u.q2).dt.days/30]
    v=np.c_[(u.x1+u.x2)/2,u.x2-u.x1,u.three]
    ys=np.log(cal["fat_lean"].loc[u.index,["stool","later"]].to_numpy(float))
    yield "diet_change",pd.factorize(u[FAM])[0],cov,v,None,ys
    d,cal,*_=pa.f.input_data()
    for tag in ("diary","stool"):
        a,t,*_=pa.dxa(d,cal,tag)
        yield "regional_"+tag,a.groups,a.controls["full"],a.raw[:,[0,2]],None,reg.raw(t,cal,"ag",tag)


def features(name,c,raw,ab,prior,tr):
    if name=="serum_pc":
        x=cv.scale(raw,tr)
        pcs=cv.pcs(ab,tr,6)
        return np.c_[c,prior,x,x*x,pcs],x*pcs
    if name=="pe_history":
        x,m=cv.scale(raw[:,:2],tr).T
        d=raw[:,2]
        return np.c_[c,prior,d[:,None]*prior,d,x,m,x*m,d*x,d*m],(d*x*m)[:,None]
    if name=="diet_change":
        avg,delta,m=cv.scale(raw,tr).T
        return np.c_[c,prior,avg,delta,m,avg*m],(delta*m)[:,None]
    x,h=cv.scale(raw,tr).T
    return np.c_[c,prior,x,h],(x*h)[:,None]


def fitted(base,product,y,tr):
    x=cv.scale(base,tr)
    v=product-product[tr].mean(0)
    mu=y[tr].mean()
    pred=mu+x@cv.solve(x,y-mu,tr,.05)
    proj=v-x@cv.solve(x,v,tr,.05)
    z=cv.scale(proj,tr)
    add=z@cv.solve(z,y-pred,tr,.35)
    return np.c_[pred,pred+add]


def score(y,g,prediction):
    err=np.square(prediction-y[None,:,None])
    sse=err.sum(1)
    by_person=err.mean(0)
    sums=np.zeros((int(g.max())+1,2))
    np.add.at(sums,g,by_person)
    weights=np.random.default_rng(82739).multinomial(len(sums),np.ones(len(sums))/len(sums),size=DRAWS)
    first,second=(weights@sums).T
    reduction=100*(1-second/first)
    base,full=sse.mean(0)
    denom=np.sum((y-y.mean())**2)
    return dict(base_r2=float(1-base/denom),pp=float(100*(base-full)/denom),
                pct=float(100*(1-full/base)),ci=np.quantile(reduction,[.025,.975]).tolist(),
                wins=int((sse[:,0]>sse[:,1]).sum()),positive=int((sums[:,0]>sums[:,1]).sum()))


def evaluate(name,g,c,raw,ab,y):
    targets=dict(prior=y[:,0],follow=y[:,1],change=y[:,1]-y[:,0],conditioned=y[:,1])
    pred={k:np.full((len(SEEDS),len(g),2),np.nan) for k in targets}
    for i,seed in enumerate(SEEDS):
        fold=cv.folds(g,seed)
        for j in range(cv.FOLDS):
            tr=fold!=j
            check(not set(g[tr])&set(g[~tr]),"whole families")
            for stage,response in targets.items():
                prior=y[:,:1] if stage=="conditioned" else np.empty((len(g),0))
                base,product=features(name,c,raw,ab,prior,tr)
                pred[stage][i,~tr]=fitted(base,product,response,tr)[~tr]
    check(all(np.isfinite(v).all() for v in pred.values()),"OOF coverage")
    return {k:dict(n=len(g),nf=int(g.max())+1,**score(target,g,pred[k])) for k,target in targets.items()}


def main():
    io.preflight()
    for key in ("class_shift","trajectory","dxa_regions","curve_panel"):
        io.result(key)
    rows={}
    for item in data():
        r=evaluate(*item)
        for phase,row in r.items():
            label=item[0]+"."+phase
            rows[label]=row
            print(label,row["n"],*[round(v,5) for v in (row["base_r2"],row["pp"],row["pct"],*row["ci"])],
                  row["wins"],row["positive"],flush=True)
    io.save(__file__,dict(seeds=SEEDS,draws=DRAWS,rows=rows),
            ["panels.py","interaction_stats.py","locked_cv.py","dxa_regions.py","lysope_specificity.py",
             "dxa_timing.py","class_shift.py","trajectory.py","after_stool.py","schedule_check.py",
             "lysope_detail.py","history_panel.py","multi_score.py"],
            ["class_shift","trajectory","dxa_regions","curve_panel"])


if __name__=="__main__":
    main()
