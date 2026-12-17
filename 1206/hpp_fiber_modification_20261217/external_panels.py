"""Test the three modifiers with other recruitment and measurement rules.

Retain clinical covariates and relative exclusions of serum_clinical.
Compare the calibrated plant-only and extended diet proxies. Check DXA in
families outside the diary roster, and an independent-family NMR surrogate
of the composite serum endpoint. NMR does not measure the selected molecule.
Use same-day assays separately to quantify how well NMR can predict that
individual annotation before considering a surrogate for it.
"""
import study_io as io
import panels as pa
import interaction_stats as st
import serum_clinical as h
import serum_entry as entry
import serum_orthogonal_assay as nm
import serum_cohort as co
import lysope_detail as ld
import numpy as np
import pandas as pd
from inventory import FAM,PID,KEY,read,date,check,raw
from schedule_check import count

DXA=("fat_lean","ag","vat")
TARGETS=(*DXA,"serum","nmr_panel","tg","tg_hdl","nonhdl","nmr_total_tg","nmr_apob")


def measured(t):
    k=ld.FIELD.split(":",1)[1]
    v=co.baseline(read(raw("lipid"),KEY+["collection_date",k],t))
    z=v.loc[~v.duplicated(PID,keep=False)].set_index(PID).reindex(t.index)
    return z[k].astype(float).where(np.isfinite(z[k].astype(float))),date(z.collection_date)


def match_stats(y,pred,g):
    sel=np.isfinite(y)&np.isfinite(pred)
    target=y[sel]
    est=pred[sel]
    return dict(n=int(sel.sum()),nf=len(np.unique(g[sel])),r=float(np.corrcoef(target,est)[0,1]),
                r2=float(1-np.mean((target-est)**2)/target.var()))


def compare_nmr(t,cal,info):
    rule,cols,apply,train=nm.training(info)
    (d,fit,dev),_,taxa,model,spec,family=info
    v=d.loc[fit]
    actual,first=measured(v)
    valid=pa.p.anchor.before(v,first,"stool")
    earlier,_=nm.samples(v,first.where(valid),cols)
    x,ok=apply(earlier)
    ix=valid&ok&actual.notna()&first.eq(earlier.date)
    check(ix.sum()>=60,"dated calibration")
    pooled=nm.n.model(train[0],train[1])
    one=nm.n.model(x[ix],actual.loc[ix].to_numpy(float))
    observed,day=measured(t)
    pre=day.lt(t.gut_date)&(t.question-day).dt.days.le(730)
    prior=nm.diary.baseline(t,rule).where(pre)
    sample,all_days=nm.samples(t,day.where(pre),cols)
    a,avail=apply(sample)
    y=cal["nmr_total_tg"]
    excluded=t[FAM].isin(family.loc[co.serum_dates().index])
    is_test=pre&avail&~excluded&day.eq(sample.date)
    check(not set(family.loc[v.index])&set(t[FAM]),"independent NMR families")
    def validate(label,truth,recipe):
        pick=is_test&truth.notna()
        beta,center=recipe
        return match_stats(truth.loc[pick].to_numpy(float),a[pick]@beta+center,t.loc[pick,FAM].to_numpy())
    met=dict(panel=validate("panel",prior,pooled),single=validate("single",observed,one),
             train_panel=len(train[1]),train_single=int(ix.sum()))
    # Never compare an earlier lipidomics score and a later predicted NMR
    # score by taking their numerical difference.
    z=y[["stool_date","later_date"]].copy()
    for time in ("stool","later"):
        w=nm.n.match(all_days,y[time+"_date"])
        x,mask=apply(w)
        z[time]=pd.Series(x@pooled[0]+pooled[1],index=t.index).where(mask&~excluded)
    z["prior_serum"]=prior.where(t.question.lt(day)&pre)
    return z,met,excluded,observed,day


def estimate(v,z,k,phase,xcol,form="clinical"):
    ok=z.later.notna()&v[pa.risk.SIZE].notna().all(axis=1)&v[xcol].notna()
    if phase in ("conditioned","change"):
        ok&=z.stool.notna()
    if phase=="prior_serum":
        ok&=z.prior_serum.notna()
    t=v.loc[ok]
    w=z.loc[ok]
    if t[FAM].nunique()<60:
        return {}
    check((t.question<t.gut_date).all() and (t.gut_date<w.later_date).all(),"clock")
    g,units=pd.factorize(t[FAM])
    x,*markers=io.dosage(t[[xcol,*io.MARKERS]].to_numpy(float)).T
    c=pa.sf.covariates(t.assign(y1=w.later_date))
    if form=="clinical":
        c=np.column_stack([c,h.models(t)[2][1]])
    paired=phase in ("conditioned","change")
    y=pa.f.measures(w,k,"stool" if paired else "")
    if phase=="conditioned":
        c=np.c_[c,y[:,0]]
    if phase=="prior_serum":
        c=np.c_[c,io.dosage(w.prior_serum.to_numpy(float))]
    target=y[:,1]-y[:,0] if phase=="change" else y[:,-1]
    ans={}
    for label,m in zip(io.MARKERS,markers,strict=True):
        ans[label]=dict(n=len(t),nf=len(units),**st.product(c,x,m,target,g))
    return ans


def main():
    io.preflight()
    io.result("phenotype_scan")
    u,cal,info=h.prepare()
    (d,fit,dev),recipe,taxa,model,spec,family=info
    ab,ix=pa.sf.stool(u,taxa)
    check(ix.equals(u.index),"questionnaire gut order")
    u[list(io.MARKERS)]=io.gut_axes(ab,taxa,u.micro.to_numpy(float))
    z,met,excluded,observed,day=compare_nmr(u,cal,info)
    print("NMR",met,flush=True)
    cal["nmr_panel"]=z
    groups=entry.partition(u,d,pa.f.fc.eligible(d),family)
    groups["all"]=u
    rows={}
    for group,t in groups.items():
        for k in (TARGETS if group=="all" else DXA):
            w=cal[k].loc[t.index]
            phases=["follow","conditioned","change"]+(["prior_serum"] if k=="nmr_panel" else [])
            fields=["x_predicted","full_fiber"]+(["recorded"] if group=="diary" else [])
            for xcol in fields:
                for phase in phases:
                    page=estimate(t,w,k,phase,xcol)
                    rows.update({".".join((group,k,xcol,phase,label)):r for label,r in page.items()})
    # Baseline LysoPE in families with NO paired lipidomics. These samples
    # are a separate pre-stool comparator, never a second prospective cohort.
    use=~excluded&u.question.lt(day)&day.lt(u.gut_date)&observed.notna()&u[pa.risk.SIZE].notna().all(axis=1)
    early=u.loc[use]
    c=np.column_stack([pa.sf.covariates(early.assign(y1=day.loc[use])),h.models(early)[2][1]])
    g=pd.factorize(early[FAM])[0]
    y=io.dosage(observed.loc[use].to_numpy(float))
    for xcol in ("x_predicted","full_fiber"):
        x,*markers=io.dosage(early[[xcol,*io.MARKERS]].to_numpy(float)).T
        for name,m in zip(io.MARKERS,markers,strict=True):
            rows["early.lysope."+xcol+".prior."+name]=dict(n=len(g),nf=int(g.max())+1,
                                                             **st.product(c,x,m,y,g))
    n=int(st.correct(list(rows.values()),"holm"))
    print("HOLM",len(rows),n)
    for k,r in sorted(rows.items(),key=lambda x:x[1]["p"]):
        if r["p"]<.005 or k.endswith("prior.three") or (
                ".x_predicted.follow." in k and (k.startswith(("all.nmr_panel","new.fat_lean","all.ag")))):
            print(k,r["n"],r["nf"],*[round(r[j],6) for j in ("beta","p","holm")])
    io.save(__file__,dict(nmr=met,rows=rows,hits=n),
            ["panels.py","interaction_stats.py","lysope_detail.py","dxa_timing.py","schedule_check.py"],
            ["phenotype_scan"])


if __name__=="__main__":
    main()
