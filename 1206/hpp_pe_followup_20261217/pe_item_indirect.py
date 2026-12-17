"""External calibration of the cooked diary item pathways.

Use only independent reference families with actual diary days between
blood and stool. Keep logged cooked-item weight separate from recorded
fiber in those same items. Compare the alternate label union. For the
repeated PE sample the only dietary inputs here are early survey fields.
"""
import pe_core as p
import pe_transport as tr
import pe_preparation as prep
import pe_calibration as cal
import pe_reference as ref
import pe_records as rec
import pe_stats as st
import pe_paths as path
import serum_refit as boot
import numpy as np
import pandas as pd
from inventory import PID,FAM,check

DRAWS=1999
SEED=419891


def frames(v):
    days=rec.da.daily(v)
    q=days.loc[ref.eligible(v,days)]
    result=[]
    for j in range(0,len(v),400):
        t=v.iloc[j:j+400]
        a=q.loc[q[PID].isin(t.index)]
        h=prep.events(t,a)
        main=prep.table(a,h)[0]
        alt=prep.table(a,h,"union")[0]
        result.append(pd.DataFrame(dict(weight=main.hot_weight,fiber=main.hot_fiber,
                union=alt.hot_weight,allveg=main.all_fiber)))
    out=pd.concat(result).reindex(v.index)
    check(np.allclose(v.log_fiber,out.allveg),"day alignment")
    return out


def inputs(r):
    v=ref.panel(r)
    keep=cal.independent(r,v)&v.question.lt(v.y0)
    lead=(v.gut_date-v.question).dt.days
    u=v.loc[keep&lead.between(1,p.co.PRE_DAYS)&v.nfood.ge(p.co.MIN_FOODS)].copy()
    check(len(u)==816 and not set(u[FAM])&set(r.t[FAM]),"transport households")
    f=frames(u)
    d=u.changed.to_numpy(float)
    s=dict(d=d,g=p.groups(u[FAM]),m=u[list(tr.MARKERS)].to_numpy(float),
           q=np.log1p(p.co.quantities(u).to_numpy(float)),c=tr.covariates(u,u.PE.to_numpy(float),d))
    z=np.log1p(np.c_[r.raw[r.sel].sum(1),r.raw[r.sel]]/.0001)
    y=r.pairs["pe"][r.sel]
    common=tr.covariates(r.t,y[:,0],r.d)
    t=dict(d=r.d,g=r.g,m=z,q=np.log1p(p.co.quantities(r.t).to_numpy(float)),
           y=y,c=common,full=np.c_[common,r.c])
    return s,t,f


def evaluate(s,t,X,rng=None):
    i,=boot.indices([s["g"]],rng)
    j,=boot.indices([t["g"]],rng)
    s,t=tr.select(s,i),tr.select(t,j)
    x=p.io.dosage(X[i])
    y=p.scaled(t["y"])
    u,w=tr.pair(s["m"],t["m"])
    point={}
    for kind,names in (("triad",["triad"]),("parallel",list(p.LABELS))):
        a=tr.marker(u,kind)
        m=tr.marker(w,kind)
        _,z=tr.predict(s,t,a,m,x)
        for k in range(x.shape[1]):
            aa=tr.a_slopes(s["c"],s["d"],x[:,k],a)
            out=path.paths(t["full"],t["d"],z[:,k],m,y[:,1],names)
            v=tr.products(aa,out,names)
            point.update({str(k)+"."+tag:float(val) for tag,val in v.items()})
    return point


def main():
    p.prepare()
    prior=p.result("pe_transport")
    p.result("pe_food_follow")
    s,t,f=inputs(p.cohort())
    ref=tr.calibration(dict(**s,x=f.allveg.to_numpy(float)),"triad")
    check(np.isclose(ref["all"]["r"],prior["validation"]["triad"]["all"]["r"]),"transport replay")
    names=["weight","fiber","union"]
    ok=f[names].notna().all(axis=1).to_numpy()
    s=tr.select(s,ok)
    s["g"]=p.groups(s["g"])
    x=f.loc[ok,names].to_numpy(float)
    print("SOURCE",len(x),int(s["g"].max()+1),int(s["d"].sum()),flush=True)
    metrics={}
    for k,name in enumerate(names):
        for kind in ("triad","parallel"):
            stats=tr.calibration(dict(**s,x=x[:,k]),kind)
            metrics[name+"."+kind]=stats
            a=stats["all"]
            print("CHECK",name,kind,p.nums(a["r"],a["r0"],a["q2"],a["gain"],*a["product"]),flush=True)
    obs=evaluate(s,t,x)
    draws=[]
    for i in range(DRAWS):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,i]))
        draws.append(evaluate(s,t,x,rng))
        if (i+1)%250==0:
            print("DRAW",i+1,flush=True)
    rows={}
    for key in obs:
        if key.endswith(".a"):
            q=np.quantile([v[key] for v in draws],[.025,.975])
            print("FIRST",names[int(key[0])],key[2:],p.nums(obs[key],*q))
            rows[key]=dict(beta=obs[key],ci=q.tolist())
    keys=[k for k in obs if k.endswith((".mid",".gap.mod"))]
    check(len(keys)==60,"path set")
    estimates=st.summarize(np.array([[v[k] for k in keys] for v in draws]),
                 np.array([obs[k] for k in keys]),keys)
    for k,r in estimates.items():
        print("PATH",names[int(k[0])],k[2:],p.nums(r["beta"],*r["ci"],*r["sim"]))
    print("EXCLUDE",sum(int(a["ci"][0]*a["ci"][1]>0) for a in estimates.values()))
    rows.update(estimates)
    meta=dict(n=len(x),nf=int(s["g"].max()+1),changed=int(s["d"].sum()))
    p.write(__file__,dict(meta=meta,metrics=metrics,names=names,rows=rows,seed=SEED,draws=DRAWS),
           ["pe_transport","pe_food_follow"])


if __name__=="__main__":
    main()
