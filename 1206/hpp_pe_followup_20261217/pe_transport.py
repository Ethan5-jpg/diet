"""Two-sample path analysis for the PE endpoint.

Two deliberately separate analyses.
1. Transport the first regression of a common cooked vegetable measure from
   independent families. The second regression uses the same food question.
2. Use real pre-stool vegetable-fiber diaries to fit the first regression
   and an external conditional-mean calibration of the diary measure. This
   substitutes E(intake | survey, microbes, history, controls) in the linear
   serum model including diet-by-microbe terms. No post-blood diary enters.

The second route assumes the conditional exposure law transports, a correctly
specified conditional mean, comparable measurements and no survey effect
beyond the modeled covariates and diary exposure. The two-sample products
are exploratory and cannot establish these assumptions or causal mediation.
"""
import pe_core as p
import pe_paths as paths
import pe_stats as st
import pe_reference as ref
import pe_calibration as cal
import pe_cooked as ck
import serum_refit as boot
import locked_cv as cv
import pandas as pd
import numpy as np
from inventory import FAM,check

SEED=443141
DRAWS=1999
MARKERS=("triad",*p.LABELS)
MODES=("cooked","calibrated")


def covariates(t,base,d):
    age=(t.age_calendar_years-50.)/10.
    sex=t.sex_code
    yr=(t.gut_date-pd.Timestamp("2019-01-01")).dt.days/365.25
    gap=(t.gut_date-t.y0).dt.days/30
    lead=(t.gut_date-t.question).dt.days/30
    return np.c_[np.ones(len(t)),age,age**2,sex,sex*age,yr,np.sin(2*np.pi*yr),
                 np.cos(2*np.pi*yr),gap,lead,base,base*d].astype(float)


def get(r):
    v=ref.panel(r)
    independent=cal.independent(r,v)&v.question.lt(v.y0)
    check(independent.sum()==847,"independent temporal comparator")
    lead=(v.gut_date-v.question).dt.days
    use=independent&lead.between(1,p.co.PRE_DAYS)&v.nfood.ge(p.co.MIN_FOODS)
    u=v.loc[use].copy()
    check(not set(u[FAM])&set(r.t[FAM]),"separate families")
    d=u.changed.to_numpy(float)
    s=dict(d=d,g=p.groups(u[FAM]),m=u[list(MARKERS)].to_numpy(float),
           q=np.log1p(p.co.quantities(u).to_numpy(float)),x=u.log_fiber.to_numpy(float),
           c=covariates(u,u.PE.to_numpy(float),d))
    z=np.log1p(np.c_[r.raw[r.sel].sum(1),r.raw[r.sel]]/.0001)
    y=r.pairs["pe"][r.sel]
    common=covariates(r.t,y[:,0],r.d)
    # Use the shared controls plus follow-up gap. Extra host terms are a
    # sensitivity choice, since they are unavailable for full calibration.
    t=dict(d=r.d,g=r.g,m=z,q=np.log1p(p.co.quantities(r.t).to_numpy(float)),y=y,
           c=common,full=np.c_[common,r.c],shared=np.c_[common,(r.t.y1-r.t.gut_date).dt.days/365.25])
    check(np.allclose(t["q"][:,0],np.log1p(ck.codes(r.t)[ck.COOK]),equal_nan=True),"first item")
    return s,t


def pair(a,b):
    # One reference and unit for both populations.
    w=p.clipped(a)
    m=w.mean(0)
    sd=w.std(0,ddof=1)
    check(np.min(sd)>1.e-7,"scale")
    return (w-m)/sd,(np.clip(b,*np.quantile(a,[.01,.99],axis=0))-m)/sd


def select(s,idx):
    return {k:v[idx] for k,v in s.items()}


def inputs(s,t,mode):
    if mode=="cooked":
        s=select(s,np.isfinite(s["q"][:,0]))
        t=select(t,np.isfinite(t["q"][:,0]))
    return s,t


def marker(m,kind):
    return m[:,:1] if kind=="triad" else m[:,1:]


def predict(s,t,u,w,x):
    # Q is not used directly in the conditional response regression.
    med=np.nanmedian(s["q"],axis=0)
    a,b=pair(np.where(np.isfinite(s["q"]),s["q"],med),np.where(np.isfinite(t["q"]),t["q"],med))
    def form(data,m,q):
        d=data["d"][:,None]
        base=np.c_[data["c"],d,m,d*m]
        return base,np.c_[base,q,d*q]
    v=form(s,u,a)
    z=form(t,w,b)
    return tuple(test@paths.solve(train,x) for test,train in zip(z,v))


def calibration(s,kind):
    fold=cv.folds(s["g"],SEED)
    est=np.zeros((len(fold),2))
    real=np.zeros_like(fold,dtype=float)
    z=np.zeros_like(s["m"])
    for j in range(cv.FOLDS):
        a,b=select(s,fold!=j),select(s,fold==j)
        u,w=pair(a["m"],b["m"])
        x,v=pair(a["x"],b["x"])
        pred=predict(a,b,marker(u,kind),marker(w,kind),x)
        est[fold==j]=np.column_stack(pred)
        real[fold==j]=v
        z[fold==j]=w
    out={}
    for label,ok in (("all",fold>=0),("no",s["d"]==0),("yes",s["d"]==1)):
        a,b=est[ok].T
        y=real[ok]
        cor=lambda a,b:float(np.corrcoef(a,b)[0,1])
        err=lambda a:np.mean((y-a)**2)
        item=dict(n=len(y),r=cor(b,y),r0=cor(a,y),q2=float(1-err(b)/y.var()),
                  gain=float(1-err(b)/err(a)),product=[cor(b*v,y*v) for v in marker(z[ok],kind).T])
        out[label]=item
    return out


def a_slopes(c,d,x,m):
    q=p.orthogonal(np.c_[c,d])
    v=np.c_[x,x*d,m]
    v-=q@(q.T@v)
    aa=paths.solve(v[:,:2],v[:,2:])
    return np.stack([aa[0],aa[0]+aa[1]])


def products(a,out,names):
    results={}
    for j,arm in enumerate(("stable","changed")):
        b=np.array([out[name+"."+arm+".b"] for name in names])
        h=np.array([out[name+"."+arm+".interaction"] for name in names])
        for i,k in enumerate(names):
            results[k+"."+arm+".a"]=a[j,i]
            results[k+"."+arm+".mid"]=a[j,i]*b[i]
            results[k+"."+arm+".mod"]=a[j,i]*h[i]
        if len(names)>1:
            results["joint."+arm+".mid"]=a[j]@b
            results["joint."+arm+".mod"]=a[j]@h
    for k in list(results):
        if ".changed." in k:
            results[k.replace(".changed.",".gap.")]=results[k]-results[k.replace(".changed.",".stable.")]
    return results


def evaluate(source,target,rng=None,meta=None):
    i,=boot.indices([source["g"]],rng)
    j,=boot.indices([target["g"]],rng)
    results={}
    for mode in MODES:
        s,t=inputs(select(source,i),select(target,j),mode)
        u,w=pair(s["m"],t["m"])
        y=p.scaled(t["y"])
        if mode=="cooked":
            x,z=pair(s["q"][:,0],t["q"][:,0])
        else:
            x=p.io.dosage(s["x"])
        aa=a_slopes(s["c"],s["d"],x,u)
        for kind,names in (("triad",["triad"]),("parallel",list(p.LABELS))):
            m=marker(w,kind)
            if mode=="calibrated":
                base,z=predict(s,t,marker(u,kind),m,x)
            if meta is not None:
                r=dict(source=len(x),target=len(z),yes=int(s["d"].sum()),
                       source_nf=int(len(np.unique(s["g"]))),target_nf=int(len(np.unique(t["g"]))),
                       sd=float(z.std(ddof=1)),mean=float(z.mean()),
                       overlap=float(((z>=x.min())&(z<=x.max())).mean()))
                if mode=="calibrated":
                    r["sd_food"]=float(np.std(z-base,ddof=1))
                else:
                    r["a_target"]=a_slopes(t["shared"],t["d"],z,m).tolist()
                meta[mode+"."+kind]=r
            for model in ("shared","full"):
                # Baseline PE and PE-by-history are in both nuisance designs.
                q=paths.paths(t[model],t["d"],z,m,y[:,1],names)
                v=products(marker(aa,kind),q,names)
                key=mode+"."+model+"."
                results.update({key+k:float(value) for k,value in v.items()})
    return results


def main():
    p.prepare()
    p.result("pe_calibration")
    p.result("pe_paths")
    s,t=get(p.cohort())
    val={k:calibration(s,k) for k in ("triad","parallel")}
    for k,table in val.items():
        for label,v in table.items():
            print("VALIDATE",k,label,v["n"],p.nums(v["r"],v["r0"],v["q2"],v["gain"],*v["product"]),flush=True)
    meta={}
    point=evaluate(s,t,meta=meta)
    for k,m in meta.items():
        print("CHECK",k,m,flush=True)
    draws=[]
    for i in range(DRAWS):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,i]))
        draws.append(evaluate(s,t,rng))
        if (i+1)%250==0:
            print("DRAW",i+1,flush=True)
    keys=[k for k in point if k.endswith(".mid") or k.endswith(".gap.mod")]
    check(len(keys)==80,"transport tests")
    rows=st.summarize(np.array([[v[k] for k in keys] for v in draws]),np.array([point[k] for k in keys]),keys)
    for k in point:
        if k.endswith(".a") and ".full." in k:
            ci=np.quantile([q[k] for q in draws],[.025,.975])
            print("FIRST",k,p.nums(point[k],*ci))
            rows[k]=dict(beta=point[k],ci=ci.tolist())
    for k in keys:
        v=rows[k]
        if v["ci"][0]*v["ci"][1]>0 or ".triad." in k or ".joint." in k:
            print("INDIRECT",k,p.nums(v["beta"],*v["ci"],*v["sim"]))
    p.write(__file__,dict(meta=meta,validation=val,point=point,rows=rows,seed=SEED,draws=DRAWS),
            ["pe_calibration","pe_paths"])


if __name__=="__main__":
    main()
