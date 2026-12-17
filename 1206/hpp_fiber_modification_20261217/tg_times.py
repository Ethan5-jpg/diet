"""Check repeated clinical TG timing, influence and CGM-style verification.

Keep one vote per participant. Compare earliest, last and geometric mean
across all available 90--1095 day tests. Only the earliest future test is
the diary_tg endpoint. Check changing the prior cutoff without implicitly
changing the body size window. All sensitivity models use clinical TG.
"""
import study_io as io
import diary_tg as dg
import panels as pa
import interaction_stats as st
import dxa_timing as dt
import stable_cv as sc
import predict_follow as pf
import locked_cv as cv
import lysope_detail as ld
import numpy as np
import pandas as pd
from inventory import FAM,PID,check
from schedule_check import count
from paths import zscore

SEED=438121


def multiple(t,z):
    lag=(z.date-z[PID].map(t.gut_date)).dt.days
    measured=z.loc[lag.between(90,1095)&z.tg.gt(0)].sort_values("date").copy()
    measured["log"]=np.log(measured.tg)
    tab=measured.groupby(PID).agg(n=("tg","size"),first=("tg","first"),day=("date","first"),
                                 last=("tg","last"),end=("date","last"),mean=("log","mean"),
                                 middle=("date","mean")).reindex(t.index)
    tab["mean"]=np.exp(tab["mean"])
    return tab


def variants(t,w):
    base=pa.p.terms(t,w,"stool")[2]
    age,sex,bmi=io.dosage(t[["age_calendar_years","sex_code","base_bmi"]].to_numpy(float)).T
    raw=t[["fiber","gut_shannon"]].to_numpy(float)
    y=pa.f.measures(w,"tg","stool")
    x,m=io.dosage(raw).T
    # Separate curvature and covariate x exposure/modifier terms.
    host=np.c_[age,sex,bmi]
    controls=np.c_[base,x*x,m*m,host*x[:,None],host*m[:,None]]
    first=pa.f.covariates(t,w,"stool")
    yield "main",base,x,m,y
    yield "minimal",first,x,m,y
    yield "host",controls,x,m,y
    yield "prior_slopes",np.c_[controls,y[:,0]*x,y[:,0]*m,y[:,0]**2],x,m,y
    plain,div=zscore(raw).T
    target=np.log(w[["stool","later"]].to_numpy(float))
    yield "unclipped",base,plain,div,(target-target.mean(0))/target[:,1].std(ddof=1)
    here=io.dosage(t[["m_fwd","panel3"]].to_numpy(float))
    yield "other_markers",np.c_[base,here,x[:,None]*here],x,m,y
    daily=io.dosage(np.log(t.kcal.to_numpy(float)))
    yield "energy",np.c_[base,daily*x,daily*m],x,m,y


def settings(t,w):
    g,ids=pd.factorize(t[FAM])
    rows={}
    main={}
    for model,c,x,m,y in variants(t,w):
        for k,resp,cov in (("follow",y[:,1],c),("change",y[:,1]-y[:,0],c),
                           ("conditioned",y[:,1],np.c_[c,y[:,0]])):
            if model=="prior_slopes" and k!="conditioned":
                continue
            r=st.product(cov,x,m,resp,g,draws=9999,seed=SEED)
            if model=="main":
                main[k]=dict(drop=dt.deletions(cov,x,m,resp,g),huber=ld.huber(cov,x,m,resp))
            rows[model+"."+k]=r
    return rows,main


def shifts(t,w,tab):
    check(np.allclose(tab["first"],w.later) and tab.day.eq(w.later_date).all(),"earliest test")
    groups=pd.factorize(t[FAM])[0]
    x,h=io.dosage(t[["fiber","gut_shannon"]].to_numpy(float)).T
    results={}
    for label,later,day in (("first","first","day"),("last","last","end"),("average","mean","middle")):
        new=w.assign(later=tab[later],later_date=tab[day])
        c=pa.p.terms(t,new,"stool")[2]
        y0,y1=pa.f.measures(new,"tg","stool").T
        for name,design,target in (("follow",c,y1),("conditioned",np.c_[c,y0],y1),("change",c,y1-y0)):
            results[label+"."+name]=st.product(design,x,h,target,groups,draws=9999,seed=SEED)
    return results


def main():
    io.preflight()
    old=io.result("diary_tg")["rows"]
    io.result("stable_cv")
    d,cal,_,_,ab,_=pa.f.input_data()
    z=cal["tg"]
    use=dg.eligible(d,z,"stool",True)
    t=d.loc[use]
    w=z.loc[use]
    clinical=pa.f.fc.read_clinical(t,"blood")[0]
    tab=multiple(t,pa.f.fc.daily(clinical,pa.f.fc.LAB[:4]+pa.f.fc.LAB[6:]))
    before=w.stool_date.lt(t["first"])
    print("SCHEDULE",len(t),count(before),count(tab.n.ge(2)),count(tab.n.ge(3)),
          *[float((s-t.gut_date).dt.days.median()) for s in (tab.day,tab.end)],flush=True)
    time=shifts(t,w,tab)
    rows,quality=settings(t,w)
    check(np.isclose(old["tg.stool.full.all.follow"]["beta"],rows["main.follow"]["beta"]),
          "same sample")
    for label,mask in dict(pre_diet=before,later_1y=(w.later_date-t.gut_date).dt.days.ge(365),
                           multiple=tab.n.ge(2),held=t.role.isin(io.s.EVAL),days=t.days.ge(6)).items():
        if t.loc[mask,FAM].nunique()<120:
            continue
        part=dg.calculate(t.loc[mask],w.loc[mask],"tg","stool",True)
        rows.update({label+"."+k:r for k,r in part.items()})
    hits=int(st.correct(list(rows.values())+list(time.values()),"holm"))
    print("GRID",len(rows)+len(time),hits)
    for group in (rows,time):
        for k,r in group.items():
            print(k,r.get("n",len(t)),*[round(r[j],6) for j in ("beta","p","score_p","holm")])
    for k,v in quality.items():
        print("ROBUST",k,v["huber"]["beta"],v["drop"]["min"],v["drop"]["max"])
    host=pf.host(t,w,"stool")
    features=t[["fiber","m_fwd","gut_shannon","panel3"]].to_numpy(float)
    raw=np.log(w[["stool","later"]].to_numpy(float))
    g=pd.factorize(t[FAM])[0]
    item=cv.Data("clinical_tg",g,host,features,ab[use],pf.outcomes(raw[:,1],raw[:,0]),t.days.to_numpy(float))
    prediction=sc.run(item)
    for phase,u in prediction.items():
        r=u["rows"]["shannon"]
        print("CV",phase,u["base_r2"],r["pp"],r["ci"],r["positive"])
    meta=dict(n=len(g),nf=int(g.max())+1,prior_before=count(before),repeated=count(tab.n.ge(2)),
              three=count(tab.n.ge(3)))
    io.save(__file__,dict(meta=meta,time=time,grid=rows,quality=quality,hits=hits,prediction=prediction),
            ["diary_tg.py","interaction_stats.py","panels.py","stable_cv.py","predict_follow.py",
             "locked_cv.py","lysope_detail.py","dxa_timing.py","schedule_check.py"],["diary_tg","stable_cv"])


if __name__=="__main__":
    main()
