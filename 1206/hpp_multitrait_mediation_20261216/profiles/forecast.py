"""Conditional prediction of later triglycerides and glucose in held-out families.

Use earlier routine tests, CGM and microbial scores as competing predictors.
No outcome fitting or model selection in either evaluation group. Conditional
performance intervals resample evaluation families within each panel.
Run from the source parent with python -B profiles/forecast.py.
"""
import os
from pathlib import Path
import sweep as s
import numpy as np
import pandas as pd
from scipy.linalg import solve
import labs
from phenotypes import distinct,read_clinical
from inventory import PID,FAM,WORK,sha,check,write
from scores import confounders
from paths import clipped,grouped

OUT=WORK/"forecast"
ASSAYS=("tg","glu")
CLOCKS=("average","nearest")
PENALTY=.05
DRAWS=19999
SEED=220481
GUT=["gut_upf","gut_fiber"]
CGM=["meanCGM","daySD","dayCV"]
BASE=["fiber","upf","bmi"]
MODELS={"diet":(), "gut":("g",), "cgm":("c",), "prior":("p",),
        "prior_gut":("p","g"), "prior_cgm":("p","c"), "all":("p","c","g")}
TESTS=(("prior","diet"),("gut","diet"),("cgm","diet"),("prior_gut","prior"),
       ("prior_cgm","prior"),("all","prior"),("all","prior_cgm"),("all","prior_gut"),
       ("prior_gut","prior_cgm"))


def temporally_ordered(d):
    """Restrict every model to the same features available by stool collection."""
    ok=(d.pre_day.lt(d["first"])&d["last"].lt(d.gut_date)&d.endCGM.lt(d.gut_date)
        &d.base_bmi_date.le(d.gut_date)&(d.post_day-d.gut_date).dt.days.between(90,1095))
    t=d.loc[ok].dropna(subset=[*GUT,*CGM,*BASE,"device","pre","post","pre_nearest","post_nearest",FAM])
    check(t.index.is_unique and t.groupby(FAM).role.nunique().max()==1,"family overlap")
    check(t.role.isin(["discovery",*s.EVAL]).all(),"roles")
    return t


def penalized(a,target,train,penalty=PENALTY):
    """Center, normalize and remove constant columns using only the training rows."""
    x=a[train]
    y=target[train]
    check(np.isfinite(x).all() and np.isfinite(y).all() and penalty>0,"training inputs")
    m,sd=x.mean(0),x.std(0)
    keep=sd>1.e-8
    z=((a[:,keep]-m[keep])/sd[keep])
    q=z[train]
    gram=q.T@q+penalty*len(q)*np.eye(q.shape[1])
    rhs=q.T@(y-y.mean())
    b=solve(gram,rhs,assume_a="pos")
    check(np.allclose(gram@b,rhs),"ridge fit")
    return y.mean()+z[~train]@b


def frozen(t,clock):
    """Discovery scores are family out-of-fold, both test scores are projections."""
    train=t.role.eq("discovery").to_numpy()
    check(not set(t.loc[train,FAM])&set(t.loc[~train,FAM]),"training leakage")
    check(t.loc[train,FAM].nunique()>=100 and t.loc[~train,FAM].nunique()>=100,"support")
    check(clock in CLOCKS,"clock")
    suffix="" if clock=="average" else "_nearest"
    outcome=t["post"+suffix].to_numpy(float)
    def features(keys):
        return clipped(t[keys].to_numpy(float),train)
    core=np.column_stack([confounders(t,train,device=True),features(BASE)])
    blocks={"p":features(["pre"+suffix]),"g":features(GUT),"c":features(CGM)}
    predictions=[]
    for v in MODELS.values():
        m=np.column_stack([core]+[blocks[k] for k in v])
        predictions.append(penalized(m,outcome,train))
    return outcome[~train],np.column_stack(predictions)


def statistics(g,y,pred,n):
    m=len(MODELS)
    check(pred.shape==(len(y),m) and np.isfinite(pred).all(),"predictions")
    e=y[:,None]-pred
    return grouped(np.column_stack([np.ones(len(y)),y,y*y,e**2,np.abs(e)]),g,n)


def metrics(v):
    n=v[:,0,None]
    den=v[:,2,None]-v[:,1,None]**2/n
    check((den>0).all(),"outcome variance")
    m=len(MODELS)
    return 100.*(1.-v[:,3:3+m]/den),v[:,3+m:]/n


def contrasts(a):
    k=list(MODELS)
    return np.column_stack([a[:,k.index(after)]-a[:,k.index(before)] for after,before in TESTS])


def weights(groups,rng,size):
    """One weight per known family. Keep both test-panel family counts fixed."""
    w=np.zeros((size,len(groups)))
    for name in s.EVAL:
        i=np.flatnonzero(groups==name)
        check(len(i)>1,"panel support")
        w[:,i]=rng.multinomial(len(i),np.full(len(i),1./len(i)),size=size)
    return w


def paired(t,draws=DRAWS):
    evals=t.loc[t.role.isin(s.EVAL)]
    g,levels=pd.factorize(evals[FAM])
    roles=evals.groupby(FAM).role.first().reindex(levels).to_numpy()
    out={}
    stats=[]
    for clock in CLOCKS:
        y,p=frozen(t,clock)
        z=statistics(g,y,p,len(levels))
        stats.append(z)
        r2,mae=metrics(z.sum(0)[None,:])
        check(np.allclose(r2[0],100*(1.-((y[:,None]-p)**2).sum(0)/np.sum((y-y.mean())**2))),
              "pooled R squared")
        check(np.allclose(mae[0],np.abs(y[:,None]-p).mean(0)),"absolute error")
        out[clock]=dict(r2={k:float(v) for k,v in zip(MODELS,r2[0],strict=True)},
                        mae={k:float(v) for k,v in zip(MODELS,mae[0],strict=True)},
                        by_group={k:metrics(z[roles==k].sum(0)[None,:])[0][0].tolist() for k in s.EVAL},
                        delta_mae=contrasts(mae)[0].tolist())
    rng=np.random.default_rng(SEED)
    dist=[np.hstack([contrasts(metrics(z.sum(0)[None,:])[0]) for z in stats])]
    for j in range(0,draws,250):
        w=weights(roles,rng,min(250,draws-j))
        dist.append(np.hstack([contrasts(metrics(w@z)[0]) for z in stats]))
    b=np.vstack(dist)
    sd=b[1:].std(0,ddof=1)
    check(sd.min()>1.e-10 and np.isfinite(b).all(),"bootstrap spread")
    crit=float(np.quantile(np.max(abs((b[1:]-b[0])/sd),axis=1),1-.05/len(ASSAYS),method="higher"))
    for i,clock in enumerate(CLOCKS):
        r=out[clock]["gains"]={}
        for j,(after,before) in enumerate(TESTS):
            slot=i*len(TESTS)+j
            point=b[0,slot]
            r[after+"_vs_"+before]=dict(value=float(point),ci=np.quantile(b[1:,slot],[.025,.975]).tolist(),
                                simultaneous=[float(point-crit*sd[slot]),float(point+crit*sd[slot])])
    return dict(train=int(t.role.eq("discovery").sum()),n=len(evals),families=len(levels),critical=crit,
                by_role={k:int((evals.role==k).sum()) for k in s.EVAL},
                lag=(evals.post_day-evals.gut_date).dt.days.quantile([.1,.5,.9]).tolist(),results=out)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=s.check_dirs()
    d=s.joined()
    z,_=read_clinical(d,"blood")
    source=distinct(z.dropna(subset=["date"]),[PID,"date"],list(ASSAYS)).reset_index()
    results={}
    for name in ASSAYS:
        t=temporally_ordered(labs.cases(d,source,name))
        results[name]=a=paired(t)
        print("SET",name,a["train"],a["n"],a["families"],a["by_role"],a["lag"])
        for clock,r in a["results"].items():
            print(clock," ".join("%s %.3f"%(key,value) for key,value in r["r2"].items()))
            for key,g in r["gains"].items():
                if clock=="average" or np.prod(g["simultaneous"])>0:
                    print("%-28s %+.4f [%+.4f,%+.4f] joint[%+.4f,%+.4f]"%
                          (key,g["value"],*g["ci"],*g["simultaneous"]))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),sweep=parent,results=results,penalty=PENALTY,draws=DRAWS,
                    tests=len(TESTS)*len(ASSAYS)*len(CLOCKS),names=list(MODELS),comparisons=TESTS,seed=SEED))
    print("FORECAST VERIFIED",sha(dest))


if __name__=="__main__":
    main()
