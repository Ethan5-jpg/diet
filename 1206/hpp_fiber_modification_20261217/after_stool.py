"""Ask whether baseline gut markers modify the association of LATER diet with Y.

Start from every eligible first stool in the 10k cohort. Require dates
stool < second survey (or entire second diary) < outcome. A usual diet
question may refer to antecedent intake. Temporal order concerns collection
only. Calibrate in separate families without any test outcomes. Conditional
analyses also control the first food proxy and its marker interaction.
"""
import study_io as io
import panels as pa
import interaction_stats as st
import numpy as np
import pandas as pd
import serum_cohort as co
import serum_exposure as ex
import serum_extension as ext
from inventory import FAM, KEY, PID, samples, check
from scores import apply_score, train_score, confounders
from schedule_check import count

TARGETS=("fat_lean","fatmass","lean","pctfat","vat","ag","trunk_limb",
         "tg","tg_hdl","nonhdl","nmr_apob","nmr_total_tg","nmr_vldl_tg",
         "meanCGM","daySD","dayCV","betweenSD")
CORE=("fat_lean","serum")
MIN=65


def ordered(gut,first,last,outcome):
    return (gut.lt(first)&first.le(last)&last.lt(outcome)&
            (outcome-gut).dt.days.between(*co.LAGS))


def population():
    h,family=co.family_map()
    for stage,col in [(co.FIRST,"gut_date"),(co.AWAY,"gut2_date")]:
        src=h[KEY].reset_index(drop=True).assign(research_stage=stage)
        r=samples(src)
        h[col]=r.loc[r.site.eq("gut")].set_index(PID).mdate
    t=h.loc[h.gut_date.notna()&h.age_calendar_years.notna()&h.sex_code.isin([0,1])].copy()
    t[FAM]=family.loc[t.index]
    q2=co.survey(t,co.AWAY)
    d2=ex.diary(t)
    valid=q2.nfood.ge(co.MIN_FOODS)&~q2.repeat_form&q2.question.gt(t.gut_date)
    t["q2"]=q2.question.where(valid)
    t["start2"]=d2["first"].where(d2["first"].gt(t.gut_date))
    t["end2"]=d2["last"].where(t.start2.notna())
    t["fiber2"]=d2.fiber.where(t.end2.notna())
    t=t.loc[t.q2.notna()|t.end2.notna()].copy()
    check(t.index.is_unique and t[FAM].notna().all(),"initial stool")
    return t,family,q2.loc[t.index]


def calendar(t):
    # ext.schedule uses "question" solely as the left anchor of the prior
    # measurement window. Here the prior exam must be in the 730 days
    # immediately before stool, independent of any questionnaire date.
    base=ext.schedule(t.assign(question=t.gut_date))
    z=co.serum_dates().reindex(t.index)
    base["serum"]=pd.DataFrame({"stool_date":z.y0.where(z.y0<t.gut_date),
                                 "later_date":z.y1.where((z.y1-t.gut_date).dt.days.between(*co.LAGS))})
    return {k:base[k] for k in (*TARGETS,"serum")}


def clocks(t):
    return {"survey":(t.q2,t.q2),"diary":(t.start2,t.end2)}


def audit(t,cal):
    out={}
    any_ok=pd.Series(False,index=t.index)
    for src,(first,last) in clocks(t).items():
        rows={}
        for k,z in cal.items():
            day=z.later_date
            ok=ordered(t.gut_date,first,last,day)
            any_ok |= ok
            paired=ok&z.stool_date.notna()
            rows[k]=dict(n=count(ok),paired=count(paired),day7=count(ok&(day-last).dt.days.ge(7)),
                         day30=count(ok&(day-last).dt.days.ge(30)),
                         tie=count(day.eq(last)),gut2=count(ok&last.lt(t.gut2_date)&t.gut2_date.lt(day)))
            if ok.sum()>=20:
                rows[k]["median_days"]=[float(x[ok].median()) for x in
                                         ((first-t.gut_date).dt.days,(day-last).dt.days)]
        out[src]=rows
    return out,any_ok


def train(t,family,q2):
    d=io.s.joined()
    q,tr,ev=ex.calibration(d,t,family)
    fit=co.fc.eligible(d)&d.role.eq("discovery")&~co.excluded(d,t,family)
    check(not set(family.loc[d.index[fit|tr]])&set(t[FAM]),"no calibration relatives")
    model=ex.models(d,q,tr)["predicted"]
    ab,taxa=io.s.abundance(d)
    a=d.loc[fit]
    gut=train_score(ab[fit],a.fiber.to_numpy(float),confounders(a,np.ones(len(a),bool)))
    stool,ix=pa.sf.stool(t,taxa)
    check(ix.equals(t.index),"stool order")
    t=t.copy()
    t[list(io.MARKERS)]=io.gut_axes(stool,taxa,apply_score(stool,gut))
    q1=co.survey(t)
    t["x1"]=ex.predict(q1,model).where((t.gut_date-q1.question).dt.days.between(1,co.PRE_DAYS))
    t["x2"]=ex.predict(q2.loc[t.index],model).where(t.q2.notna())
    check(t.x2.notna().equals(t.q2.notna()),"second survey")
    info=dict(food=int(tr.sum()),gut=len(a),test=len(t),nf=int(t[FAM].nunique()),
              repeat=ex.metrics(t,t.x2,t.fiber2))
    return pa.risk.enrich(t),info

def assays(t,cal,family):
    # Fit a serum direction only if enough truly prospective observations
    # exist. Until then the serum audit counts visits, not score coverage.
    z=cal["serum"]
    if not any(t.loc[ordered(t.gut_date,a,b,z.later_date),FAM].nunique()>=MIN
               for a,b in clocks(t).values()):
        return
    d=io.s.joined()
    _,_,spec,_=pa.sf.fit_data(d,t,family)
    rule=spec[("lipid","fiber")]
    v=t.join(co.serum_dates())
    waves=pa.sf.paired(v,rule[0])
    for key,w in zip(("stool","later"),waves,strict=True):
        z[key]=pd.Series(io.s.score_profile(w,rule)[0],index=t.index).where(z[key+"_date"].notna())
        z[key+"_date"]=z[key+"_date"].where(z[key].notna())


def test(t,z,k,src,paired,spec):
    start,end=clocks(t)[src]
    ok=ordered(t.gut_date,start,end,z.later_date)
    if paired:
        ok &= z.stool_date.notna()
    if spec=="past_food":
        ok &= t.x1.notna()
    if spec=="lag7":
        ok &= (z.later_date-end).dt.days.ge(7)
    if spec=="size":
        ok &= t[pa.risk.SIZE].notna().all(axis=1)
    if t.loc[ok,FAM].nunique()<MIN:
        return {}
    s=z.loc[ok]
    v=t.loc[ok].assign(y1=s.later_date)
    if paired:
        check((s.stool_date<v.gut_date).all(),"paired prior")
    g,ids=pd.factorize(v[FAM])
    xcol="x2" if src=="survey" else "fiber2"
    x,*markers=io.dosage(v[[xcol,*io.MARKERS]].to_numpy(float)).T
    design=np.column_stack([pa.sf.covariates(v),(s.later_date-end.loc[ok]).dt.days/30])
    if k in co.fc.CGM:
        for a in (("later","stool") if paired else ("later",)):
            design=np.column_stack([design,pd.get_dummies(s[a+"_device"],dtype=float)])
    if spec=="size":
        design=np.column_stack([design,io.dosage(v[pa.risk.SIZE]),pa.risk.habits(v)])
    y=pa.f.measures(s,k,"stool" if paired else "")
    out={}
    for label,m in zip(io.MARKERS,markers,strict=True):
        c=design
        if spec=="past_food":
            x1=io.dosage(v.x1.to_numpy(float))
            c=np.c_[c,x1,x1*m]
        responses=({"change":(c,y[:,1]-y[:,0]),"conditioned":(np.c_[c,y[:,0]],y[:,1])}
                   if paired else {"follow":(c,y[:,0])})
        for stage,(a,resp) in responses.items():
            row=st.product(a,x,m,resp,g,draws=4999 if k in CORE and spec=="time" else 0)
            out[stage+"."+label]=dict(n=len(g),nf=len(ids),**row)
    return out


def main():
    io.preflight()
    io.result("schedule_check")
    t,family,q2=population()
    cal=calendar(t)
    coverage,any_ok=audit(t,cal)
    for src,rows in coverage.items():
        for k,v in rows.items():
            print("ORDER",src,k,*[v[j] for j in ("n","paired","day7","day30","tie","gut2")],
                  v.get("median_days"),flush=True)
    u,info=train(t.loc[any_ok],family,q2)
    print("FITS",info,flush=True)
    cal={k:z.loc[u.index].copy() for k,z in cal.items()}
    assays(u,cal,family)
    rows={}
    for k,z in cal.items():
        for src in clocks(u):
            for paired in (False,True):
                for spec in (("time","past_food","lag7","size") if k in CORE else ("time",)):
                    page=test(u,z,k,src,paired,spec)
                    rows.update({k+"."+src+"."+spec+"."+key:r for key,r in page.items()})
    core=[r for k,r in rows.items() if k.split(".")[0] in CORE and ".time." in k]
    # Retain empty cells as p=1, even if the later diet is usually after Y.
    total=(len(TARGETS)+1+3*len(CORE))*2*3*3
    n0=int(st.correct(core,"holm_core",len(CORE)*2*3*3))
    n1=int(st.correct(list(rows.values()),"holm",total))
    print("HOLM",len(core),n0,len(rows),total,n1)
    for k,r in sorted(rows.items(),key=lambda a:a[1]["p"]):
        if (k.split(".")[0] in CORE and ".time." in k) or r["p"]<.01:
            print(k,r["n"],r["nf"],*[round(r[a],6) for a in ("beta","p","holm")])
    io.save(__file__,dict(coverage=coverage,info=info,grid=total,rows=rows),
            ["interaction_stats.py","panels.py","schedule_check.py"],["schedule_check"])


if __name__=="__main__":
    main()
