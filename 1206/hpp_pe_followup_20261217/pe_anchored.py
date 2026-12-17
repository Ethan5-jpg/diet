"""Bound the interpretation of the PE participants' later food records.

Estimate the *group* difference between later measured intake and earlier
survey-predicted levels. Use an unrelated sample for the six-item model,
and a second unrelated sample with actual paired records to measure bias.
In a sensitivity analysis subtract the held-out group-specific bias in
predicted change. Both estimates require transport assumptions, neither is
observed change from the years leading up to a positive history response.
"""
import pe_core as p
import pe_stats as st
import pe_reference as ref
import pe_calibration as cal
import pe_longitudinal as ln
import pe_records as rec
import pe_preparation as prep
import pe_sources as src
import serum_refit as boot
from inventory import check,PID,FAM
import numpy as np
import pandas as pd

SEED=451121
DRAWS=1999
KEYS=("density","veg","hot_weight","hot_fiber","salad_fiber","fruit","bread","plant4")


def food(t,days):
    frames=[]
    for i in range(0,len(t),390):
        u=t.iloc[i:i+390]
        a=days.loc[days[PID].isin(u.index)]
        hot=prep.table(a,prep.events(u,a))[0]
        s=src.source_table(u,a,rec.events(u,a))
        field=a.groupby(PID).density.mean()
        check(np.allclose(s.fiber_veg,hot.all_fiber.reindex(u.index)),"vegetable source")
        v=pd.DataFrame(dict(density=field,veg=s.fiber_veg,hot_weight=hot.hot_weight,
            hot_fiber=hot.hot_fiber,salad_fiber=hot.salad_fiber,fruit=s.fiber_fruit,
            bread=s.fiber_bread,plant4=s.fiber_plant4))
        frames.append(v)
    return pd.concat(frames).reindex(t.index)[list(KEYS)].to_numpy(float)


def package(t,q,g,a,b=None):
    check(t.index.equals(q.index),"form order")
    f=np.log1p(p.co.quantities(q).to_numpy(float))
    d=q[p.co.STABLE].ne(0).to_numpy(float)
    age=(t.age_calendar_years-50)/10.
    x=np.c_[age,t.sex_code,d,f]
    ok=np.isfinite(a).all(1)&(np.isfinite(f).sum(1)>=p.co.MIN_FOODS)
    if b is not None:
        ok&=np.isfinite(b).all(1)
    result=dict(x=x[ok],g=p.groups(np.asarray(g)[ok]),d=d[ok],y=a[ok])
    if b is not None:
        result["later"]=b[ok]
    return result


def inputs(r):
    v=ref.panel(r)
    keep=cal.independent(r,v)&v.question.lt(v.y0)
    lead=(v.gut_date-v.question).dt.days
    u=v.loc[keep&lead.between(1,p.co.PRE_DAYS)&v.nfood.ge(p.co.MIN_FOODS)]
    days=rec.da.daily(u)
    a=food(u,days.loc[ref.eligible(u,days)])
    check(len(u)==816 and np.allclose(u.log_density,a[:,0]),"reference")
    source=package(u,u,u[FAM],a)
    t,q,g,*_=ln.paired()
    _,early,_=ln.history(t,q)
    t,q=t.loc[early],q.loc[early]
    check(len(t)==559 and not set(u[FAM])&set(r.parts[5].loc[t.index]),"disjoint")
    days=rec.da.daily(t)
    a,b=[food(t,days.loc[days.research_stage.eq(stage)]) for stage in (p.co.FIRST,p.co.AWAY)]
    check(np.allclose(t.fiber,a[:,0]) and np.allclose(t.r_fiber,b[:,0]),"paired days")
    validation=package(t,q,g[early],a,b)
    daily=rec.da.daily(r.t)
    h=rec.summaries(r.t,daily)
    t=r.t.loc[h.density.notna()]
    a=food(t,daily.loc[daily.research_stage.eq(p.co.AWAY)])
    target=package(t,t,t[FAM],a)
    check(len(target["y"])==84 and target["d"].sum()==41,"observed PE diaries")
    return source,validation,target


def predict(train,y,x):
    # No serum, microbial measures or second diary covariates enter here.
    med=np.nanmedian(train,axis=0)
    def fill(v):
        return np.where(np.isfinite(v),v,med)
    a=fill(train)
    mu=a.mean(0)
    std=a.std(0)
    def design(v):
        return np.c_[np.ones(len(v)),(fill(v)-mu)/np.maximum(std,1.e-5)]
    z=design(train)
    penalty=np.diag([0.]+[5.]*(z.shape[1]-1))
    weights=np.linalg.solve(z.T@z+penalty,z.T@y)
    return np.maximum(0.,design(x)@weights)


def group(mat,d):
    v=np.stack([mat[d==i].mean(0) for i in (0,1)])
    return np.r_[v,(v[1]-v[0])[None,:]]


def evaluate(source,validation,target,rng=None,info=None):
    def resample(w):
        i,=boot.indices([w["g"]],rng)
        return {k:a[i] for k,a in w.items()}
    u,v,t=map(resample,(source,validation,target))
    fit=predict(u["x"],u["y"],np.r_[v["x"],t["x"]])
    a,b=np.split(fit,[len(v["x"])])
    real=v["later"]-v["y"]
    proxy=v["later"]-a
    observed=group(t["y"],t["d"])
    predicted=group(b,t["d"])
    raw=observed-predicted
    bias=group(proxy-real,v["d"])
    if info is not None:
        def correlation(x,y):
            return [float(np.corrcoef(s,k)[0,1]) for s,k in zip(x.T,y.T,strict=True)]
        info.update(validation_true=group(real,v["d"]).tolist(),
            validation_proxy=group(proxy,v["d"]).tolist(),bias=bias.tolist(),
            prior=predicted.tolist(),follow=observed.tolist(),
            baseline_r=correlation(a,v["y"]),change_r=correlation(proxy,real),
            error=np.sqrt(np.mean((a-v["y"])**2,axis=0)).tolist(),
            target_r=correlation(b,t["y"]))
    return {label+"."+group_name+"."+key:float(val)
        for label,mat in (("proxy",raw),("calibrated",raw-bias))
        for group_name,row in zip(("no","yes","gap"),mat,strict=True)
        for key,val in zip(KEYS,row,strict=True)}


def main():
    p.prepare()
    p.result("pe_item_indirect")
    p.result("pe_longitudinal")
    s,v,t=inputs(p.cohort())
    meta=[]
    for u in (s,v,t):
        item=[len(u["g"]),int(u["g"].max()+1),int(u["d"].sum())]
        meta.append(item)
        print("GROUP",*item,flush=True)
    info={}
    point=evaluate(s,v,t,info=info)
    for j,k in enumerate(KEYS):
        print("ACCURACY",k,p.nums(*[info[h][j] for h in ("baseline_r","change_r","error","target_r")],
            *[info[h][i][j] for h in ("validation_true","validation_proxy","bias","prior","follow") for i in (0,1)]))
    keys=list(point)
    a=np.empty((DRAWS,len(point)))
    for i in range(DRAWS):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,i]))
        draw=evaluate(s,v,t,rng)
        a[i]=[draw[k] for k in keys]
    rows=st.summarize(a,np.array(list(point.values())),keys)
    for k,w in rows.items():
        print("SHIFT",k,p.nums(w["beta"],*w["ci"],*w["sim"]))
    p.write(__file__,dict(meta=meta,info=info,keys=KEYS,rows=rows,seed=SEED,draws=DRAWS),
        ["pe_item_indirect","pe_longitudinal"])


if __name__=="__main__":
    main()
