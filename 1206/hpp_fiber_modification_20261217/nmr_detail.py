"""Stress tests of the questionnaire x Shannon finding for later NMR TG.

Keep NMR, clinical assays and lipidomics distinct. Compare the same NMR
participants using the extended survey and, where available, the observed
diary. Decompose total TG using VLDL TG, particle counts and log ratios.
Use pre-stool TG where available and exclude paired lipidomics families.
All post-selection comparisons retain the original search limitation.
"""
import study_io as io
import panels as pa
import interaction_stats as st
import dxa_timing as dt
import external_panels as ep
import lysope_detail as ld
import lysope_specificity as lp
import serum_clinical as h
import serum_cohort as co
import fiber_nmr as nm
import serum_entry as entry
import numpy as np
import pandas as pd
from inventory import FAM,check
from schedule_check import count

DRAWS=19999


def series(v,w,k,source,extra=False):
    paired=source=="paired"
    fields=["x_predicted","full_fiber"]+(["recorded"] if source=="diary" else [])
    ok=w.later.notna()&v[fields+pa.risk.SIZE].notna().all(1)
    if paired:
        ok &= w.stool.notna()
    if v.loc[ok,FAM].nunique()<50:
        return {},{},{}
    u=v.loc[ok]
    z=w.loc[ok]
    check((u.question<u.gut_date).all() and (u.gut_date<z.later_date).all(),"sequence")
    if paired:
        check((z.stool_date<u.gut_date).all(),"prior")
    c=np.c_[pa.sf.covariates(u.assign(y1=z.later_date)),h.models(u)[2][1]]
    g,fam=pd.factorize(u[FAM])
    y=pa.f.measures(z,k,"stool" if paired else "")
    items={"follow":(c,y[:,-1])}
    if paired:
        items.update(prior=(c,y[:,0]),change=(c,y[:,1]-y[:,0]),
                     conditioned=(np.c_[c,y[:,0]],y[:,1]))
    div=io.dosage(u.shannon.to_numpy(float))
    x=io.dosage(u[fields].to_numpy(float)).T
    rows={}
    contrasts={}
    for time,(a,b) in items.items():
        for j,key in enumerate(fields):
            fit=st.product(a,x[j],div,b,g,draws=DRAWS)
            rows[time+"."+key]=dict(n=len(g),nf=len(fam),**fit)
            if j:
                contrasts[time+"."+key]=lp.compare(a,x[0],div,x[j],div,b,g)["gap"]
    diag={}
    if extra:
        main=x[0]
        cov=np.c_[c,main**2,div**2,u.sex_code*main,u.sex_code*div,
                  u.age_calendar_years*main,u.age_calendar_years*div].astype(float)
        rows["flexible"]=dict(n=len(g),nf=len(fam),**st.product(cov,main,div,y[:,-1],g,draws=DRAWS))
        diag=dict(huber=ld.huber(c,main,div,y[:,-1]),
                  deletion=dt.deletions(c,main,div,y[:,-1],g),
                  days=float((z.later_date-u.gut_date).dt.days.median()))
    return rows,contrasts,diag


def fractions(raw):
    a=raw[["total_tg","vldl_tg","vldl_p"]]
    good=np.isfinite(a).all(axis=1)&a.gt(0).all(axis=1)
    l=np.log(a.loc[good])
    t=pd.DataFrame(dict(total=l.total_tg,vl=l.vldl_tg,particles=l.vldl_p,
                        per_particle=l.vldl_tg-l.vldl_p,relative=l.vldl_tg-l.total_tg))
    return t


def components(t,z):
    v=t.loc[z.later.notna()&t[pa.risk.SIZE].notna().all(1)]
    w=z.loc[v.index]
    daily=pa.f.fc.assay(v,"nmr",["vldl_tg","total_tg","vldl_p"])
    raw=nm.match(daily,w.later_date)
    mat=fractions(raw)
    u=v.loc[mat.index]
    check(np.allclose(raw.loc[u.index,"total_tg"],w.loc[u.index,"later"]),"same date")
    c=np.c_[pa.sf.covariates(u.assign(y1=w.loc[u.index,"later_date"])),h.models(u)[2][1]]
    x,m=io.dosage(u[["x_predicted","shannon"]].to_numpy(float)).T
    g,fam=pd.factorize(u[FAM])
    # Same individuals and common scale, without winsorizing these log contrasts.
    vals=(mat-mat.mean())/mat.total.std(ddof=1)
    res={k:dict(n=len(g),nf=len(fam),**st.product(c,x,m,val.to_numpy(),g,draws=DRAWS))
         for k,val in vals.items()}
    b={k:r["beta"] for k,r in res.items()}
    check(np.isclose(b["vl"],b["particles"]+b["per_particle"]) and
          np.isclose(b["relative"],b["vl"]-b["total"]),"log identities")
    return res


def main():
    io.preflight()
    previous=io.result("external_panels")["rows"]
    v,cal,info=h.prepare()
    (d,_,_),_,taxa,_,_,family=info
    ab,ix=pa.sf.stool(v,taxa)
    check(ix.equals(v.index),"ordering")
    v[list(io.MARKERS)]=io.gut_axes(ab,taxa,v.micro.to_numpy(float))
    overlap=v[FAM].isin(family.loc[co.serum_dates().index])
    parts=entry.partition(v,d,pa.f.fc.eligible(d),family)
    sub=dict(all=v,paired=v,outside=v.loc[~overlap],no_lipid_record=v.loc[v.rx_lipids.eq(0)],
             unchanged=v.loc[v[co.STABLE].eq(0)],**parts)
    rows={}
    contrasts={}
    diag={}
    for k in ("nmr_total_tg","tg"):
        for source,t in sub.items():
            prefix=k+"."+source+"."
            r,ct,extra=series(t,cal[k].loc[t.index],k,source,source=="all")
            rows.update({prefix+name:q for name,q in r.items()})
            contrasts.update({prefix+name:q for name,q in ct.items()})
            if extra:
                diag[k]=extra
        old=previous["all."+k+".x_predicted.follow.shannon"]["beta"]
        check(np.isclose(old,rows[k+".all.follow.x_predicted"]["beta"]),"external estimate")
    rows.update({"partition."+k:r for k,r in components(v,cal["nmr_total_tg"]).items()})
    common=cal["tg"].later_date.eq(cal["nmr_total_tg"].later_date)
    hit=int(st.correct(list(rows.values())+list(contrasts.values()),"holm"))
    print("SUPPORT",count(common),"HOLM",len(rows)+len(contrasts),hit)
    for k,r in rows.items():
        if not k.startswith("tg.") or ".all." in k or ".diary." in k or r["p"]<.05:
            print(k,r["n"],*[round(r[j],6) for j in ("beta","p","score_p","holm")])
    for k,r in diag.items():
        print("DIAG",k,r["days"],r["huber"]["beta"],r["deletion"]["min"],r["deletion"]["max"])
    for k,r in contrasts.items():
        if ".all." in k or ".diary." in k or r["p"]<.05:
            print("COMPARE",k,*[round(r[j],6) for j in ("beta","p","holm")])
    io.save(__file__,dict(rows=rows,comparisons=contrasts,hits=hit,diag=diag,same_day=count(common)),
            ["panels.py","external_panels.py","interaction_stats.py","lysope_detail.py",
             "lysope_specificity.py","dxa_timing.py","schedule_check.py"],["external_panels"])


if __name__=="__main__":
    main()
