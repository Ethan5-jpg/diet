"""Feasibility analysis of ordered modification and mediation in one panel.

First gut marker -> later recorded diet -> second gut score -> later TG.
Audit possible DXA/lipidomics post-diary and post-stool windows, including
the case in which other diary days would follow the required cut-off.
For clinical TG pick the earliest qualifying date AFTER both later diary
and stool. Evaluate the old 90--1095 day window and a second-stool anchor
of 1--365 days. These are exploratory small-sample diagnostics, separate
from the original >=50-family analysis. No substitution for lipidomics.
"""
import study_io as io
import panels as pa
import day_audit as day
import clinical_later as cl
import decompose as de
import numpy as np
import pandas as pd
from inventory import FAM,PID,check
from schedule_check import count

SEED=761224
DRAWS=1999


def windows(t,z):
    gut=z[PID].map(t.gut_date)
    gut2=z[PID].map(t.gut2_date)
    lag=(z.date-gut).dt.days
    lag2=(z.date-gut2).dt.days
    return {"prior":lag.between(-730,-1),"first":lag.between(90,1095)&lag2.gt(0),
            "second":lag2.between(1,365)}


def dates(t,z,k):
    out={}
    for name,sel in windows(t,z).items():
        data=z.loc[sel].sort_values("date",ascending=name!="prior").drop_duplicates(PID)
        q=data.set_index(PID).reindex(t.index)
        out[name+"_date"]=q.date
        out[name]=q[k].astype(float)
    return pd.DataFrame(out,index=t.index)


def prepare():
    all_t,all_family=day.cohort()
    rec=cl.samples(all_t[cl.KEY].reset_index(drop=True).assign(research_stage=day.AWAY))
    all_t["gut2_date"]=rec.loc[rec.site.eq("gut")].set_index(PID).mdate
    t=all_t
    q=day.daily(t)
    q=q.loc[(q.research_stage==day.AWAY)&q.lag.gt(0)&q.lag.le(1094)]
    pre=q.loc[q.date.lt(q[PID].map(t.gut2_date))]
    diary=day.split(t,pre,day.AWAY,1,1094)
    full=day.split(t,q,day.AWAY,1,1094)
    ok=diary.days.ge(3)
    t[["end2","start2","x2","kcal2","days2"]]=diary[["end","start","fiber","kcal","days"]]
    t["entire"]=full.days.ge(3)&full.end.lt(t.gut2_date)
    gut=t.loc[ok]
    check(gut.gut_date.lt(gut.start2).all() and gut.end2.lt(gut.gut2_date).all(),"order")
    report={}
    for k,z in day.tables(t):
        lag=(z.date-z[PID].map(t.gut_date)).dt.days
        last=z.loc[lag.between(90,1095)].groupby(PID).date.max()
        eligible=q.loc[q.date.lt(q[PID].map(last))]
        partial=day.split(t,eligible,day.AWAY,1,1094)
        earlier=partial.days.ge(3)
        tab={"before_outcome":count(earlier)}
        for key,sel in windows(t,z).items():
            if key!="prior":
                ids=z.loc[sel,PID]
                tab[key]=count(ok&t.index.isin(ids))
                tab[key+"_entire"]=count(t.entire&t.index.isin(ids))
        print("CLOCK",k,tab,flush=True)
        report[k]=tab
        if k=="tg":
            assay=dates(gut,z,k)
    test=gut.loc[assay[["first","second"]].notna().any(axis=1)].copy()
    spec,taxa,n=cl.fit_score(test,all_family)
    test=test.join(cl.gut(test,spec,taxa,day.FIRST))
    test=test.join(cl.gut(test,spec,taxa,day.AWAY).add_suffix("2"))
    return test,assay.loc[test.index],dict(time=report,training=n)


def regress(c,x,w,y):
    u=np.c_[c,x]*w[:,None]
    fit,_,rank,_=np.linalg.lstsq(u,y*w,rcond=1.e-10)
    check(rank==np.linalg.matrix_rank(c)+x.shape[1],"identification")
    return fit[-x.shape[1]:]


def point(c,v,y,w):
    x,m,h,p=v.T
    a0,=regress(c,x[:,None],w,m)
    direct,b,dx=regress(c,np.c_[x,m,x*m],w,y)
    result=dict(a=a0,b=b,mid=a0*b,mediated_int=a0*dx)
    for key,z in (("shannon",h),("three",p)):
        ax,_,az=regress(c,np.c_[x,z,x*z],w,m)
        _,bm,_,_,_,bz=regress(c,np.c_[x,m,x*m,z,x*z,m*z],w,y)
        _,_,main=regress(c,np.c_[x,z,x*z],w,y)
        result[key+"_gap"]=2*(az*bm+ax*bz)
        result[key+"_product"]=main
    return result


def fit(t,z,k,which):
    use=z[k].notna()
    if which=="entire":
        use &= t.entire
    if which=="paired":
        use &= z.prior.notna()
    v=t.loc[use]
    w=z.loc[use]
    g,ids=pd.factorize(v[FAM])
    if len(ids)<25:
        return {}
    check(w[k+"_date"].gt(v.gut2_date).all(),"prospective outcome")
    # Fix recipe, winsorization and scales. Exponential household weights
    # avoid singular duplicated designs in very small exploratory cohorts.
    x,m,h,p,m0=io.dosage(v[["x2","score2","shannon","three","score"]].to_numpy(float)).T
    cov=np.c_[np.ones(len(v)),(v.age_calendar_years-50)/10,v.sex_code,m0,np.log(v.kcal2)]
    cov=cov.astype(float)
    target=pa.f.measures(w.rename(columns={k:"later"}),"tg","prior" if which=="paired" else "")
    if which=="paired":
        check(w.prior_date.lt(v.gut_date).all(),"pre-exposure TG")
        cov=np.c_[cov,target[:,0]]
    def run(weight):
        return point(cov,np.c_[x,m,h,p],target[:,-1],np.sqrt(weight[g]))
    pt=run(np.ones(len(ids)))
    rng=np.random.default_rng(SEED)
    samples=[run(rng.exponential(size=len(ids))) for _ in range(DRAWS)]
    res=de.summary(pt,samples,["mid","mediated_int","shannon_product","three_product","shannon_gap","three_gap"])
    days=[float(a.dt.days.median()) for a in (v.start2-v.gut_date,v.gut2_date-v.end2,w[k+"_date"]-v.gut2_date)]
    return dict(n=len(g),nf=len(ids),days=days,**res)


def main():
    io.preflight()
    io.result("clinical_later")
    t,z,meta=prepare()
    rows={}
    for k in ("first","second"):
        for which in ("entire","partial","paired"):
            r=fit(t,z,k,which)
            if r:
                print(k,which,r["n"],r["nf"],r["days"],flush=True)
                rows[k+"."+which]=r
                for name,res in r["rows"].items():
                    if which=="entire" or res["ci"][0]*res["ci"][1]>0:
                        print(name,*[round(q,5) for q in (res["value"],*res["ci"],*res.get("sim",[]))])
    io.save(__file__,dict(rows=rows,seed=SEED,**meta),
            ["panels.py","after_stool.py","day_audit.py","clinical_later.py","decompose.py",
             "schedule_check.py","interaction_stats.py"],["clinical_later"])


if __name__=="__main__":
    main()
