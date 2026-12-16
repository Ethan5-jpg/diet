"""Estimate usual fibre density from food questions alone.

Validate against independent diary panels before looking at serum results.
Never substitute a later diary for an earlier exposure. Learn transformations,
coefficients and imputation using unrelated discovery participants only.
    python -B profiles/serum_exposure.py
"""
import os
from pathlib import Path
from hashlib import sha256
import json
import sweep as s
import serum_cohort as co
import numpy as np
import pandas as pd
from inventory import WORK, KEY, FAM, PID, DAY, check, read, date, sha, write
from paths import orthogonal, clipped

OUT=WORK/"serum_exposure"
PENALTY=.10
MEASURES=("predicted","plants","quantity","choice","quarter","three_quarters")
CODES={"bread":range(1,5),"cereal":range(1,6)}


def predictors(t,variant="predicted"):
    check(variant in MEASURES,"exposure specification")
    less={"quarter":.25,"three_quarters":.75}.get(variant,.5)
    z=co.quantities(t,less)
    if variant=="choice":
        # Sensitivity to simultaneous numeric and categorical entries.
        for k in co.FOODS:
            z.loc[t[co.fields(k)[1]].eq(-10),k]=less
    z=np.log1p(z)
    if variant=="plants":
        return z[list(co.FOODS[:4])]
    if variant=="quantity":
        return z
    for k,levels in CODES.items():
        items=t["diet_"+k+"_type"].map(lambda a:np.asarray(a,dtype=float).ravel())
        for code in levels:
            # Multiple choices are possible. Negative codes never indicate a food type.
            z[k+str(code)]=items.map(lambda a:float(code in a))
    return z


def transform(v,scale):
    lo,hi,med,mu,sd=np.asarray(scale,float)
    a=np.clip(np.where(np.isfinite(v),v,med),lo,hi)
    return (a-mu)/sd


def learn(v,y,variant):
    check(np.isfinite(y).all() and np.isfinite(v).any(0).all() and len(y)==len(v),"fit data")
    lo,hi,med=np.nanquantile(v,[.01,.99,.5],axis=0)
    lo=np.where(hi<=lo,np.nanmin(v,axis=0),lo)
    hi=np.where(hi<=lo,np.nanmax(v,axis=0),hi)
    a=np.clip(np.where(np.isfinite(v),v,med),lo,hi)
    scale=np.stack([lo,hi,med,a.mean(0),np.maximum(a.std(0),1.e-8)])
    a=transform(v,scale)
    y=clipped(y)
    if variant=="plants":
        w=np.ones(a.shape[1])/a.shape[1]
        intercept=0.
    else:
        w=np.linalg.solve(a.T@a+np.eye(a.shape[1])*len(a)*PENALTY,a.T@(y-y.mean()))
        intercept=float(y.mean())
    return dict(variant=variant,scale=scale.tolist(),weights=w.tolist(),intercept=intercept)


def predict(t,spec):
    v=predictors(t,spec["variant"]).to_numpy(float)
    z=transform(v,spec["scale"])@np.asarray(spec["weights"])+spec["intercept"]
    return pd.Series(z,index=t.index).where(t.nfood.ge(co.MIN_FOODS)&~t.repeat_form)


def calibration(d,t,family):
    q=co.survey(d)
    lead=(d.gut_date-q.question).dt.days
    ok=(co.fc.eligible(d)&~co.excluded(d,t,family)&lead.between(1,co.PRE_DAYS)
        &q.nfood.ge(co.MIN_FOODS)&~q.repeat_form)
    groups=family.reindex(d.index)
    train=ok&d.role.eq("discovery")
    ev=ok&d.role.isin(s.EVAL)&~groups.isin(groups[train])
    check(int(train.sum())>=500 and not set(groups[train])&set(family.loc[t.index]),"fit families")
    return q,train,ev


def models(d,q,train):
    tq=q.loc[train]
    y=d.loc[train,"fiber"].to_numpy(float)
    return {k:learn(predictors(tq,k).to_numpy(float),y,k) for k in MEASURES}


def stamp(recipes):
    return sha256(json.dumps(recipes,sort_keys=True,allow_nan=False).encode()).hexdigest()


def diary(t,stage=co.AWAY):
    v=read(co.FOOD,DAY+["fiber_eligible","energy_eligible","energy_kcal","fiber_g"],t)
    v=v.loc[v.cohort.eq("10k")&v.research_stage.eq(stage)&v.fiber_eligible&v.energy_eligible].copy()
    v["date"]=date(v.date)
    check(not v.duplicated(DAY).any() and v.date.notna().all()
          and v.energy_kcal.between(500,4000).all() and v.fiber_g.ge(0).all(),"diary records")
    v["density"]=1000*v.fiber_g/v.energy_kcal
    y=v.groupby(PID).agg(first=("date","min"),last=("date","max"),
                        fiber=("density","mean"),days=("date","size"))
    ok=y.days.ge(3)&(y["last"]-y["first"]).dt.days.le(90)
    return y.loc[ok].reindex(t.index)


def metrics(t,x,y,units=True):
    valid=x.notna()&y.notna()&t.age_calendar_years.notna()&t.sex_code.notna()
    v=t.loc[valid]
    res=dict(n=len(v),families=int(v[FAM].nunique()))
    if res["families"]<20:
        return res
    a=x[valid].to_numpy(float)
    b=y[valid].to_numpy(float)
    c=np.column_stack([np.ones(len(v)),v.age_calendar_years,v.sex_code])
    q=orthogonal(c)
    def cor(v,w):
        return float(np.corrcoef(v,w)[0,1])
    slope=np.cov(a,b,ddof=0)[0,1]/a.var()
    res.update(r=cor(a,b),partial=cor(a-q@(q.T@a),b-q@(q.T@b)),
               spearman=cor(pd.Series(a).rank(),pd.Series(b).rank()),
               slope=float(slope),sd_x=float(a.std()),sd_y=float(b.std()))
    if units:
        res.update(r2=float(1.-np.mean((a-b)**2)/b.var()),bias=float((a-b).mean()),
                   mae=float(np.abs(a-b).mean()))
    return res


def inputs():
    t,family=co.locked()
    d=s.joined()
    q,train,ev=calibration(d,t,family)
    spec=models(d,q,train)
    return t,family,d,q,train,ev,spec


def locked():
    u=inputs()
    info=s.get(OUT/"estimates.json")
    check(info["code"]==sha(Path(__file__)) and info["model"]==stamp(u[-1]),"questionnaire fit changed")
    return u


def validate(t,d,q,train,ev,spec):
    probes={}
    for k,rule in spec.items():
        est=predict(q,rule)
        probes[k]=metrics(d,est.where(ev),d.fiber,k!="plants")
    for role in s.EVAL:
        probes[role]=metrics(d,predict(q,spec["predicted"]).where(ev&d.role.eq(role)),d.fiber)
    early=co.clock(t)["ordered"]
    later=diary(t)
    q2=co.survey(t,co.AWAY)
    timely=(later["first"]-q2.question).dt.days.abs().le(180)
    probes["earlier_to_later"]=metrics(t,predict(t,spec["predicted"]).where(early),later.fiber)
    probes["same_later"]=metrics(t,predict(q2,spec["predicted"]).where(timely),later.fiber)
    stable=t[co.STABLE].eq(0)
    probes["stable"]=metrics(t,predict(t,spec["predicted"]).where(early&stable),later.fiber)
    print("TRAIN",int(train.sum()),"PAIR",int(early.sum()),"LATER DIARY",int(later.fiber.notna().sum()))
    for k,row in probes.items():
        if "r" in row:
            print(k,*(round(row[z],4) for z in ("n","families","r","partial","spearman","slope","sd_x","sd_y")),
                  round(row.get("r2",0),4))
        else:
            print(k,"insufficient validation")
    return probes


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=co.OUT/"estimates.json"
    t,family,d,q,train,ev,spec=inputs()
    probes=validate(t,d,q,train,ev,spec)
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),model=stamp(spec),
                    trained=int(train.sum()),validation=probes))
    print("SERUM EXPOSURE VERIFIED",sha(dest))


if __name__=="__main__":
    main()
