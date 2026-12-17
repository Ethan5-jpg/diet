"""How much do diary availability, coding and covariate choices matter?

No observation is reclassified on the basis of PE. Use only earlier host
traits, survey, first stool and prior PE for out-of-family diary weights.
Intervals with weights are conditional on the fitted weight function.
Jackknife calculations hold the exposure and response scales fixed.
"""
import pe_core as p
import pe_cooked as ck
import pe_stats as st
import pe_preparation as prep
import pe_vegetable as veg
import locked_cv as cv
from inventory import PID,check
import numpy as np
from scipy.special import expit

SEED=123971


def propensity(features,seen,g):
    """Fixed ridge logistic model in 5 folds of households."""
    folds=cv.folds(g,SEED)
    out=np.full(len(g),np.nan)
    for j in range(cv.FOLDS):
        tr=folds!=j
        check(not set(g[tr])&set(g[~tr]),"training overlap")
        mat=np.c_[np.ones(len(g)),cv.scale(features,tr,False)]
        a=mat[tr]
        b=np.zeros(a.shape[1])
        penalty=np.diag([0.]+[10.]*(len(b)-1))
        for _ in range(50):
            prob=expit(a@b)
            grad=a.T@(prob-seen[tr])+penalty@b
            h=a.T@((prob*(1-prob))[:,None]*a)+penalty
            delta=np.linalg.solve(h,grad)
            b-=delta
            if np.max(np.abs(delta))<1.e-9:
                break
        check(np.max(np.abs(delta))<1.e-7,"convergence")
        out[~tr]=expit(mat[~tr]@b)
    check(np.isfinite(out).all(),"weights")
    return out


def fit(c,x,d,z,y,g,weights=None,jack=False):
    a,b,w=st.design(c,x,d,z)
    s=np.ones(len(x)) if weights is None else np.sqrt(weights)
    v=np.c_[a,b]*s[:,None]
    u=w*s[:,None]
    beta,inf,_,rank,_=p.st.fit(v,u,y*s,g)
    r=p.st.interval(beta[0],inf[:,0])
    r["rank"]=rank
    if jack:
        values=[]
        for k in range(int(g.max()+1)):
            take=g!=k
            residual=st.residual(v[take],u[take])[:,0]
            check(residual@residual>1.e-12,"residual variation")
            values.append(float((residual@(y*s)[take])/(residual@residual)))
        a=np.asarray(values)
        j=(a-a.mean())*np.sqrt((len(a)-1.)/len(a))
        r["jack"]=p.st.interval(beta[0],j)
    return r


def inputs(r):
    q=veg.daily(r.t,p.co.AWAY)
    h=veg.means(r.t,q)
    take=h.days.ge(3)
    t=r.t.loc[take]
    days=q.loc[q[PID].isin(t.index)]
    a=prep.events(t,days)
    main=prep.table(days,a,"full")[0]
    other=prep.table(days,a,"union")[0]
    u=main.hot_weight.reindex(r.t.index).to_numpy(float)
    w=other.hot_weight.reindex(r.t.index).to_numpy(float)
    changed=(prep.tag(a,"full")=="hot")!=(prep.tag(a,"union")=="hot")
    moved=r.t.index.isin(a.loc[changed,PID])
    check(np.allclose(u[~moved],w[~moved],equal_nan=True),"same labels")
    v=main.all_fiber.reindex(r.t.index).to_numpy(float)
    seen=np.isfinite(u+w+v)
    check(seen.sum()==84 and moved.sum()==11,"diary support")
    z=r.a.raw[r.sel,3]
    score=r.t.x_predicted.to_numpy(float)
    cook=np.log1p(ck.codes(r.t)[ck.COOK])
    inputs=np.c_[r.c,r.d,r.y[:,0],z,score,np.nan_to_num(cook),np.isfinite(cook)]
    pr=propensity(inputs,seen,r.g)
    weights=seen.mean()/np.clip(pr,.1,.95)
    ws=weights[seen]
    meta=dict(n=int(seen.sum()),moved=int(moved.sum()),eff=float(ws.sum()**2/(ws@ws)),
       range=np.quantile(pr[seen],[.05,.5,.95]).tolist(),brier=float(np.mean((pr-seen)**2)),
       intercept=float(seen.var()))
    values=dict(estimate=score,form=cook,vegetable=v,main=u,union=w,agreement=np.where(moved,np.nan,u))
    return values,weights,meta


def models(c,x,d,z,y,g,host,timing,weight=None):
    out={}
    # Independent curvature by history, host-by-term confounding,
    # separate nuisance slopes and prior level as a competing moderator.
    curv=np.c_[x*x,z*z]
    host_terms=np.c_[host*x[:,None],host*z[:,None],host*d[:,None]]
    for phase in ("change","conditioned"):
        q=p.precov(c,d,y,phase)
        u=p.series(y)[phase]
        design=dict(main=q,curved=np.c_[q,curv,curv*d[:,None]],host=np.c_[q,host_terms],
            arms=np.c_[q,q*d[:,None]],duration=np.c_[q,timing])
        if phase=="conditioned":
            design["baseline"]=np.c_[q,y[:,0]*x,y[:,0]*z,y[:,0]*x*d,y[:,0]*z*d,y[:,0]*x*z]
        for k,a in design.items():
            row=fit(a,x,d,z,u,g,jack=k=="main")
            row["n"]=len(g)
            out[phase+"."+k]=row
        if weight is not None:
            row=fit(q,x,d,z,u,g,weight)
            row["n"]=len(g)
            out[phase+".weighted"]=row
    return out


def main():
    p.prepare()
    prior=p.result("pe_hot_markers")["rows"]
    p.result("pe_label_transfer")
    r=p.cohort()
    values,w,meta=inputs(r)
    print("DIARY",meta,flush=True)
    host=np.c_[r.t.age_calendar_years,r.t.sex_code,r.c[:,-3]]
    t=r.t
    timing=np.c_[(t.gut_date-t.y0).dt.days/30,(t.gut_date-t.question).dt.days/30,t.cover0,t.cover1]
    out={}
    for name,data in values.items():
        ok=np.isfinite(data)
        x,z=p.io.dosage(np.c_[data,r.a.raw[r.sel,3]][ok]).T
        fitw=w[ok] if name in ("vegetable","main","union") else None
        result=models(r.c[ok],x,r.d[ok],z,p.scaled(r.y[ok]),p.groups(r.g[ok]),host[ok],timing[ok],fitw)
        if name in ("form","main","union"):
            tag="item" if name=="main" else name
            check(np.isclose(result["change.main"]["beta"],prior[tag+".PE.change"]["triad"]["beta"]),"anchor")
        out.update({name+"."+k:v for k,v in result.items()})
    p.st.correct(list(out.values()),"holm")
    for k,v in out.items():
        j=v.get("jack")
        print("MODEL",k,v["n"],v["rank"],p.nums(v["beta"],*v["ci"],v["p"],v["holm"]),
             p.nums(*j["ci"],j["p"]) if j else "")
    p.write(__file__,dict(meta=meta,rows=out,seed=SEED),["pe_hot_markers","pe_label_transfer"])


if __name__=="__main__":
    main()
