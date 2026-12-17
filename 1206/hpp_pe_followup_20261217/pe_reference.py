"""Pre-stool PE timing control in families outside the original PE sample.

Take the first serum specimen, then qualifying actual days, then first stool.
Also require the earlier history questionnaire and document its exact date.
Its validation subset excludes all training households for the original PE
scales and survey predictor. No later PE outcome is replaced or imputed.
"""
import pe_core as p
import pe_stats as st
import pe_calendar as cal
import pe_cooked as cook
import pe_vegetable as veg
import pe_records as rec
from inventory import check,read,KEY,PID,FAM,raw,date
import pandas as pd
import numpy as np


def eligible(t,q):
    y=q[PID].map(t.y0)
    g=q[PID].map(t.gut_date)
    ok=q.date.gt(y)&q.date.lt(g)&(q.date-y).dt.days.le(90)&q.research_stage.eq(p.co.FIRST)
    return ok


def panel(r):
    t,_=rec.da.cohort()
    t=t.loc[~t[FAM].isin(r.t[FAM])].copy()
    fields=cal.assay_fields(r.names)
    labs=p.co.baseline(read(raw("lipid"),KEY+["collection_date",*fields],t))
    labs=labs.loc[~labs.duplicated(PID,keep=False)].set_index(PID)
    t["y0"]=date(labs.collection_date)
    values=labs[fields].reindex(t.index).to_numpy(float)
    good=np.isfinite(values).sum(1)>=4
    t=t.loc[good&t.y0.lt(t.gut_date)]
    q=p.co.survey(t)
    t=t.join(q)
    v=t.loc[t[p.co.STABLE].isin([0,1,2])&t.question.lt(t.gut_date)]
    days=rec.da.daily(v)
    use=eligible(v,days)
    people=days.loc[use].groupby(PID).size()
    v=v.loc[people.reindex(v.index).ge(3)].copy()
    v["changed"]=v[p.co.STABLE].ne(0).astype(float)
    v["model"]=p.ex.predict(v,r.parts[4]["predicted"])
    c=cook.codes(v)
    v["cooked"]=np.log1p(c[cook.COOK])
    v["uncooked"]=np.log1p(c[cook.RAW])
    ab,ids=p.pa.sf.stool(v,r.parts[6])
    check(ids.equals(v.index) and not set(v[FAM])&set(r.t[FAM]),"separate families")
    mat=ab[:,p.panel_indices(r.parts[6])]
    for k,z in zip([*p.LABELS,"triad"],np.c_[mat,mat.sum(1)].T,strict=True):
        v[k]=np.log1p(z/.0001)
    _,limits,*_=r.recipe
    select=[r.recipe[0].index(n) for n in r.names]
    a,b,u,w=[np.asarray(z)[select] for z in limits]
    y=labs.loc[v.index,fields].to_numpy(float)
    v["PE"]=np.nanmean((np.clip(y,a,b)-u)/w,axis=1)
    d,_,tr,_,_,family,_,_,_,fit=r.parts
    v["independent"]=~v[FAM].isin(family.loc[d.index[tr|fit]])
    print("REFERENCE",len(v),v[FAM].nunique(),int(v.independent.sum()),flush=True)
    blocks=[]
    for i in range(0,len(v),650):
        u=v.iloc[i:i+650]
        days=veg.daily(u,p.co.FIRST)
        blocks.append(days.loc[eligible(u,days)])
    allq=pd.concat(blocks)
    a=veg.means(v,allq)
    check(a.days.ge(3).all() and v.y0.lt(a.start).all() and v.gut_date.gt(a.end).all(),"diary placement")
    for k in ("days","kcal","fiber","density","other"):
        v["log_"+k]=a[k]
    return v


def analyze(v):
    rows={}
    profile={}
    tests=[]
    for subset,mask in (("all",v.gut_date.notna()),("external",v.independent),
                        ("early_form",v.question.lt(v.y0))):
        if mask.sum()<100:
            continue
        t=v.loc[mask]
        d=t.changed.to_numpy(float)
        age=(t.age_calendar_years.to_numpy(float)-50)/10.
        sex=t.sex_code.to_numpy(float)
        yr=(t.y0-pd.Timestamp("2019-01-01")).dt.days.to_numpy(float)/365.25
        controls=np.c_[np.ones(len(t)),age,age*age,sex,age*sex,yr,np.sin(2*np.pi*yr),np.cos(2*np.pi*yr),
                       (t.gut_date-t.y0).dt.days/30,t.log_days,np.log(t.log_kcal)]
        g=p.groups(t[FAM])
        meta=dict(n=len(t),nf=int(g.max()+1),changed=int(d.sum()),
            gap=float((t.gut_date-t.y0).dt.days.median()))
        print("GROUP",subset,meta,flush=True)
        for k in ("model","cooked","uncooked","log_density","log_fiber","log_other"):
            use=t[k].notna().to_numpy()
            if min(d[use].sum(),use.sum()-d[use].sum())<40:
                continue
            c=controls[use]
            y=p.zscore(t.loc[use,"PE"].to_numpy(float))
            x=p.io.dosage(t.loc[use,k].to_numpy(float))
            gx=p.groups(g[use])
            val=t.loc[use,k].to_numpy(float)
            if k in ("cooked","uncooked"):
                val=np.expm1(val)
            h=st.test(c,d[use],p.clipped(val),gx)[0]
            h["means"]=[float(val[d[use]==j].mean()) for j in (0.,1.)]
            h["n"]=len(val)
            profile[subset+"."+k]=h
            for axis in ("triad",*p.LABELS):
                z=p.io.dosage(t.loc[use,axis].to_numpy(float))
                a=st.single(c,x,d[use],z,y,gx)[0]
                rows[subset+"."+k+"."+axis]=a
                tests.append(a["gap"])
        profile[subset+".meta"]=meta
    p.st.correct(tests,"holm")
    desc=[r for k,r in profile.items() if not k.endswith(".meta")]
    p.st.correct(desc,"holm")
    return rows,profile


def main():
    p.prepare()
    p.result("pe_calendar")
    p.result("pe_vegetable")
    r=p.cohort()
    t=panel(r)
    rows,stats=analyze(t)
    for k,h in stats.items():
        if "means" in h:
            print("HISTORY",k,h["n"],p.nums(*h["means"],h["beta"],*h["ci"],h["p"],h["holm"]))
    for k,w in rows.items():
        h=w["gap"]
        print("TEST",k,p.nums(h["beta"],*h["ci"],h["p"],h["holm"]))
    p.write(__file__,dict(rows=rows,profile=stats),["pe_calendar","pe_vegetable"])


if __name__=="__main__":
    main()
