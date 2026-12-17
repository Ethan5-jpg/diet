"""Observed second diaries with subsequent blood tests, never lipidomics.

Choose the first valid clinical blood measurement strictly AFTER the
eligible second diary. Compare to prior pre-stool values. Also enumerate
and evaluate the four-stage order M1 < X2 < M2 < Y if sufficiently covered.
For temporal clarity the later mediator has to precede that same test.
"""
import study_io as io
import day_audit as day
import after_stool as a
import panels as pa
import interaction_stats as st
import decompose as de
import numpy as np
import pandas as pd
import serum_refit as h
from inventory import DAY,FAM,PID,KEY,check,samples
from scores import train_score,confounders,apply_score
from paths import orthogonal,zscore
from schedule_check import count

TARGETS=("tg","tg_hdl","nonhdl")
MIN=50
DRAWS=1999


def nearest(t,z,k):
    lag=(z.date-z[PID].map(t.gut_date)).dt.days
    after=z.date.gt(z[PID].map(t.end2))
    out={}
    for label,sel in (("stool",lag.between(-730,-1)),("later",after&lag.between(*a.co.LAGS))):
        v=z.loc[sel].sort_values("date",ascending=label=="later").drop_duplicates(PID)
        w=v.set_index(PID).reindex(t.index)
        out[label]=w[k].astype(float)
        out[label+"_date"]=w.date
    return pd.DataFrame(out,index=t.index)


def fit_score(t,family):
    d=io.s.joined()
    fit=a.co.fc.eligible(d)&d.role.eq("discovery")&~a.co.excluded(d,t,family)
    v=d.loc[fit]
    check(not set(family.loc[v.index])&set(t[FAM]),"training exclusion")
    ab,taxa=io.s.abundance(d)
    spec=train_score(ab[fit],v.fiber.to_numpy(float),confounders(v,np.ones(len(v),bool)))
    return spec,taxa,len(v)


def gut(t,spec,taxa,stage):
    ab,ix=pa.sf.stool(t,taxa,stage)
    marker=apply_score(ab,spec)
    return pd.DataFrame(io.gut_axes(ab,taxa,marker),index=ix,columns=io.MARKERS)


def prepare():
    t,family=day.cohort()
    q=day.daily(t)
    first=day.split(t,q,day.FIRST,-365,-1)
    second=day.split(t,q,day.AWAY,1,1094)
    u=t.loc[second.days.ge(3)].copy()
    u[["end2","start2","x2","kcal2","days2"]]=second.loc[u.index,["end","start","fiber","kcal","days"]]
    u["x1"]=first.fiber.where(first.days.ge(3))
    check(u.start2.gt(u.gut_date).all() and u.start2.le(u.end2).all(),"diary timeline")
    rec=samples(u[KEY].reset_index(drop=True).assign(research_stage=day.AWAY))
    u["gut2_date"]=rec.loc[rec.site.eq("gut")].set_index(PID).mdate
    cal={k:nearest(u,z,k) for k,z in day.tables(u) if k in TARGETS}
    any_y=pd.concat([v.later for v in cal.values()],axis=1).notna().any(axis=1)
    test=u.loc[any_y].copy()
    spec,taxa,n=fit_score(test,family)
    test=test.join(gut(test,spec,taxa,day.FIRST))
    test=test.join(gut(test,spec,taxa,day.AWAY).add_suffix("2"))
    return test,{k:v.loc[test.index] for k,v in cal.items()},n


def controls(v,day):
    age=(v.age_calendar_years.to_numpy(float)-50)/10
    sex=v.sex_code.to_numpy(float)
    t=(v.gut_date-pd.Timestamp("2019-01-01")).dt.days.to_numpy()/365.25
    gap=(day-v.end2).dt.days/365.25
    elapsed=(v.start2-v.gut_date).dt.days/365.25
    return np.c_[np.ones(len(v)),age,sex,age**2,t,gap,elapsed,np.log(v.kcal2),np.log(v.days2)]


def assess(t,z,k,spec):
    pick=z.later.notna()
    paired=spec!="all"
    if paired:
        pick&=z.stool.notna()
    if spec=="earlier_food":
        pick&=t.x1.notna()
    if spec=="lag30":
        pick&=(z.later_date-t.end2).dt.days.ge(30)
    v=t.loc[pick]
    w=z.loc[pick]
    if v[FAM].nunique()<MIN:
        return {}
    check(w.later_date.gt(v.end2).all() and (not paired or w.stool_date.lt(v.gut_date).all()),"chronology")
    y=pa.f.measures(w,k,"stool" if paired else "")
    c=controls(v,w.later_date)
    g,fam=pd.factorize(v[FAM])
    x,*m=io.dosage(v[["x2",*io.MARKERS]].to_numpy(float)).T
    page={}
    for name,u in zip(io.MARKERS,m,strict=True):
        design=c
        if spec=="earlier_food":
            old=io.dosage(v.x1.to_numpy(float))
            design=np.c_[c,old,old*u]
        items=dict(follow=(design,y[:,-1]))
        if paired:
            items.update(prior=(design,y[:,0]),conditioned=(np.c_[design,y[:,0]],y[:,1]),
                         change=(design,y[:,1]-y[:,0]))
        for stage,(cov,resp) in items.items():
            r=st.product(cov,x,u,resp,g,draws=4999)
            page[stage+"."+name]=dict(n=len(g),nf=len(fam),**r)
    return page


def later_mediation(t,z,k):
    pick=t.end2.lt(t.gut2_date)&t.gut2_date.lt(z.later_date)&t.score2.notna()
    v=t.loc[pick]
    w=z.loc[pick]
    meta=dict(n=count(pick),paired=count(pick&z.stool.notna()))
    if v[FAM].nunique()<MIN:
        return meta
    c=controls(v,w.later_date)
    g=pd.factorize(v[FAM])[0]
    y=pa.f.measures(w,k,"")
    raw=v[["x2","score2","shannon","three","score"]].to_numpy(float)
    def effect(i):
        u=io.dosage(raw[i])
        r=de.calc(np.c_[c[i],u[:,4]],u[:,:4],y[i])[0]
        return {key:r[key] for key in ("a","b","mid","mediated_int","shannon_gap","three_gap")}
    point=effect(np.arange(len(v)))
    rng=np.random.default_rng(612004)
    samples=[effect(h.indices([g],rng)[0]) for _ in range(DRAWS)]
    return dict(**meta,analysis=de.summary(point,samples,["mid","mediated_int","shannon_gap","three_gap"]))


def main():
    io.preflight()
    support=io.result("day_audit")["late"]
    t,cal,training=prepare()
    info={}
    rows={}
    for k,z in cal.items():
        ok=z.later.notna()
        check(ok.sum()==support[k]["day3"],"all later dates")
        d=t.loc[ok]
        info[k]=dict(n=len(d),nf=int(d[FAM].nunique()),paired=count(ok&z.stool.notna()),
                     median=float((z.later_date.loc[ok]-d.end2).dt.days.median()),
                     next_stool=later_mediation(t,z,k))
        print(k,info[k],flush=True)
        for spec in ("all","paired","earlier_food","lag30"):
            sub=assess(t,z,k,spec)
            rows.update({k+"."+spec+"."+name:r for name,r in sub.items()})
    hit=int(st.correct(list(rows.values()),"holm",len(TARGETS)*3*(1+3*4)))
    print("HOLM",len(rows),hit)
    for k,r in sorted(rows.items(),key=lambda v:v[1]["p"])[:10]:
        print(k,r["n"],*[round(r[j],5) for j in ("beta","p","score_p","holm")])
    io.save(__file__,dict(info=info,training=training,rows=rows),
            ["panels.py","interaction_stats.py","day_audit.py","after_stool.py","decompose.py",
             "schedule_check.py"],["day_audit"])


if __name__=="__main__":
    main()
