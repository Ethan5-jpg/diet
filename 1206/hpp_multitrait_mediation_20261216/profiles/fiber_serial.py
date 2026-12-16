"""Test a temporally bracketed chain with observed routine TG and glucose.

No lipidomic measurement is represented as occurring after stool. Require a
paired, same-day TG and glucose test before the diary, another 90+ days after
stool and 90+ days before DXA. The earlier molecular and glucose scores are
covariates only. Linear path products are descriptive. An ordered sequence
alone does not establish sequential ignorability or a cause.
    python -B profiles/fiber_serial.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_calendar as fc
import fiber_partition as p
import fiber_anchor as a
import fiber_forward as f
import numpy as np
import pandas as pd
from inventory import FAM, PID, WORK, check, sha, write
from phenotypes import read_clinical
from paths import zscore, clipped, many, orthogonal, family_test, adjusted

OUT=WORK/"fiber_serial"
LAB=("tg","glu")
Y=("log_ratio","log_size")
MODEL=("common","prior","full","early_profiles","prior_scan")
TEST=("gut_to_lab","gut_to_dxa","gut_then_lab","gut_without_lab","lab_without_gut")


def dates(t,daily,day):
    check(not daily.duplicated([PID,"date"]).any(),"duplicate daily")
    ok=daily[list(LAB)].gt(0).all(1)&np.isfinite(daily[list(LAB)]).all(1)
    u=daily.loc[ok&daily[PID].isin(t.index),[PID,"date",*LAB]]
    index=u[PID]
    before=(index.map(t["first"])-u.date).dt.days
    later=(u.date-index.map(t.gut_date)).dt.days
    gap=(index.map(day)-u.date).dt.days
    first=before.between(1,730)
    last=later.between(90,1095)&gap.ge(90)
    def choose(mask,direction):
        return u.loc[mask].sort_values("date",ascending=direction).drop_duplicates(PID).set_index(PID)
    return choose(first,False).reindex(t.index),choose(last,True).reindex(t.index)


def chain(c,x,m,t,y,g):
    """Recursive triangular regression and joint tests. Include shared-family covariance."""
    q=orthogonal(c)
    z=np.column_stack([x,m,t,y])
    z-=q@(q.T@z)
    nf=int(g.max())+1
    def fit(k):
        b=z[:,:k]
        r=np.linalg.solve(b.T@b,b.T)
        coef=r@z[:,k]
        u=(z[:,k]-b@coef)[:,None]*r.T
        prob,_,df=family_test(coef,u,g,nf,q.shape[1]+k)
        return [(coef[j],df[:,j],prob[j]) for j in range(k)]
    def product(*parts):
        values=np.array([v[0] for v in parts])
        der=sum(h[1]*np.prod(np.delete(values,j)) for j,h in enumerate(parts))
        return dict(value=float(np.prod(values)),se=float(np.linalg.norm(der)),
                    p=float(max(h[2] for h in parts)),coefficients=values.tolist(),
                    component_p=[float(h[2]) for h in parts])
    (alpha,)=fit(1)
    gamma,beta=fit(2)
    direct,theta,link=fit(3)
    ab=product(alpha,beta)
    serial=product(alpha,beta,link)
    other=product(alpha,theta)
    lab=product(gamma,link)
    r=many(q,x,m,y,g)
    gut=dict(value=float(r["ab"][0]),se=float(r["sab"][0]),p=float(r["joint"][0]))
    check(np.isclose(gut["value"],serial["value"]+other["value"]),"chain identity")
    check(np.isclose(r["total"][0],direct[0]+gut["value"]+lab["value"]),"total")
    return dict(zip(TEST,(ab,gut,serial,other,lab),strict=True))


def analyze(t,cal,early,late,label):
    g,units=pd.factorize(t[FAM])
    out=dict(n=len(t),nf=len(units))
    if len(units)<f.MIN:
        return out
    z=cal["fatmass"].loc[t.index]
    before,after=early.loc[t.index],late.loc[t.index]
    intervals=[t["first"]-before.date,t.gut_date-t["last"],after.date-t.gut_date,
               z.later_date-after.date]
    out["days"]=[float(v.dt.days.median()) for v in intervals]
    check(all(v.dt.days.min()>=lo for v,lo in zip(intervals,(1,1,90,90),strict=True)),"order")
    clock=np.column_stack([intervals[0].dt.days/365,intervals[2].dt.days/365])
    ref="stool" if label=="prior_scan" else ""
    blocks,scale,_=p.inputs(t,cal,ref)
    design="common" if label in ("common","prior") else "past_dxa" if ref else "full"
    c,y=blocks[design]
    c=np.column_stack([c,clock])
    if label!="common":
        c=np.column_stack([c,clipped(np.log(before[list(LAB)].to_numpy(float)))])
    if label=="early_profiles":
        c=np.column_stack([c,clipped(t[["score_lipid","score_cgm"]].to_numpy(float)),
                           t.frac_lipid,t.frac_cgm,pd.get_dummies(t.device,dtype=float),
                           (t.gut_date-t.serum_day).dt.days/30])
    x,m=zscore(clipped(t[["fiber","m_fwd"]].to_numpy(float))).T
    q=zscore(clipped(np.log(after[list(LAB)].to_numpy(float))))
    y=(y-y.mean(axis=0))/scale
    result={}
    for j,lab in enumerate(LAB):
        for k in Y:
            result[lab+"_"+k]=chain(c,x,m,q[:,j],y[:,p.Y.index(k)],g)
    return dict(**out,results=result)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=p.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(p.__file__)),"timing inputs")
    d,cal,tr,ev,ab,_=f.input_data()
    a1,spec=a.anchors(d,tr,ev,ab)
    t=a1.loc[p.support(d,cal).loc[a1.index]]
    z=cal["fatmass"].loc[t.index]
    daily=fc.daily(read_clinical(t,"blood")[0],LAB)
    early,late=dates(t,daily,z.later_date)
    use=early.date.notna()&late.date.notna()
    mask=a.eligible(t,z,"with_cgm")
    baseline=p.support(d,cal,"stool").loc[t.index]
    rows={}
    for label in MODEL:
        ok=use.copy()
        if label=="early_profiles":
            ok &= mask
        if label=="prior_scan":
            ok &= baseline
        rows[label]=analyze(t.loc[ok],cal,early,late,label)
    # The gut-to-blood path repeats over DXA endpoints and vice versa.
    tests={}
    for label,row in rows.items():
        for k in Y:
            for lab in LAB:
                rec=row.get("results",{}).get(lab+"_"+k,{})
                for name,v in rec.items():
                    key=(label,None if name=="gut_to_dxa" else lab,None if name=="gut_to_lab" else k,name)
                    tests.setdefault(key,[]).append(v)
    size=len(MODEL)*(len(LAB)+len(Y)+len(LAB)*len(Y)*(len(TEST)-2))
    for group,h in zip(tests.values(),adjusted([v[0]["p"] for v in tests.values()],size=size),strict=True):
        check(np.ptp([v["p"] for v in group])<1.e-9,"repeated tests")
        for v in group:
            v["holm"]=float(h)
    print("CHAIN",len(tests),size,TEST)
    for label,row in rows.items():
        print(label,row["n"],row["nf"],row.get("days"))
        for key,rec in row.get("results",{}).items():
            print(label,key," ".join("%+.4f/%.3g"%(v["value"],v["holm"]) for v in rec.values()),
                  np.round(rec["gut_then_lab"]["coefficients"],4))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),training=spec,
                    n_ordered=int(late.date.notna().sum()),planned=size,estimated=len(tests),panels=rows))
    print("SERIAL VERIFIED",sha(dest))


if __name__=="__main__":
    main()
