"""Broaden the history-first design to paired and later cardiometabolic traits.

Start with a valid pre-stool questionnaire, regardless of first diary status.
Reserve every family with any eligible follow-up before fitting all three
directions. Compare dated clinical, DXA, liver, arterial, glucose, NMR and
serum measurements. Serum intensity, clinical blood tests and NMR traits
are separate outcomes. No change score is inferred from unmatched visits.
    python -B profiles/serum_extension.py
"""
from pathlib import Path
import os
import sweep as s
import serum_cohort as co
import serum_exposure as e
import serum_forward as m
import fiber_assay_dates as audit
import fiber_calendar as fc
import phenotypes as ph
import numpy as np
import pandas as pd
from inventory import KEY, PID, FAM, WORK, samples, sha, check, write
from scores import confounders, train_score
from paths import clipped, zscore, adjusted

OUT=WORK/"serum_extension"
BLOOD=("tg","hdl","ldl","tc","tg_hdl","nonhdl","hba1c","glu","alt","ggt","urate")
NMR=tuple("nmr_"+k for k in fc.NMR)
TARGETS=("serum",*NMR,*BLOOD,*fc.DXA,*fc.CHECKS,*fc.CGM,"wht")
MIN=60


def population():
    h,family=co.family_map()
    r=samples(h[KEY].reset_index(drop=True))
    h["gut_date"]=r.loc[r.site.eq("gut")].set_index(PID).mdate
    v=h.loc[h.gut_date.notna()&h.age_calendar_years.notna()&h.sex_code.isin([0,1])].copy()
    v=v.join(co.survey(v))
    v[FAM]=family.reindex(v.index)
    v=v.loc[(v.gut_date-v.question).dt.days.between(1,co.PRE_DAYS)&v.nfood.ge(co.MIN_FOODS)]
    check(v.index.is_unique and not v.repeat_form.any() and v[FAM].notna().all(),"history roster")
    return v,family


def windows(t,z,k):
    valid=np.isfinite(z[k])&z.date.notna()
    if k in m.f.LOG:
        valid&=z[k].gt(0)
    data=z.loc[valid,[PID,"date",k]]
    check(not data.duplicated([PID,"date"]).any(),"daily measurements")
    delta=(data.date-data[PID].map(t.gut_date)).dt.days
    early=(data[PID].map(t.question)-data.date).dt.days
    out={}
    for phase,ok in (("stool",delta.lt(0)&early.le(730)),("later",delta.between(*fc.LAGS))):
        rows=data.loc[ok].sort_values("date",ascending=phase=="later").drop_duplicates(PID)
        v=rows.set_index(PID).reindex(t.index)
        out[phase]=v[k].astype(float)
        out[phase+"_date"]=v.date
    return pd.DataFrame(out,index=t.index)


def schedule(t):
    cal={}
    for z,names in fc.tables(t):
        for k in names:
            if k in TARGETS:
                cal[k]=windows(t,z,k)
        if "waist" in names and "height" in names:
            cal["wht"]=windows(t,z.assign(wht=z.waist/z.height),"wht")
    g=ph.cgm(t)
    for k in fc.CGM:
        r={}
        for label,prefix in (("stool",""),("later","wave2_")):
            x=g[prefix+"startCGM"]
            y=g[prefix+"endCGM"]
            valid=(y.lt(t.gut_date)&(t.question-x).dt.days.le(730) if not prefix else
                   (x-t.gut_date).dt.days.ge(90)&(y-t.gut_date).dt.days.le(1095))
            ok=valid&x.le(y)&g[prefix+"device"].notna()&g[prefix+k].notna()
            r[label]=g[prefix+k].where(ok)
            r[label+"_date"]=(x if prefix else y).where(ok)
            r[label+"_device"]=g[prefix+"device"].where(ok)
        cal[k]=pd.DataFrame(r,index=t.index)
    check(set(cal)==set(TARGETS)-{"serum"} and len(TARGETS)==len(set(TARGETS)),"all target dates")
    return cal


def training(t,family,held):
    d=s.joined()
    ban=co.excluded(d,held,family)
    fit=fc.eligible(d)&d.role.eq("discovery")&~ban
    u=d.loc[fit]
    q,tr,ev=e.calibration(d,held,family)
    check(not set(family.loc[u.index])&set(held[FAM]) and
          not set(family.loc[d.index[tr]])&set(held[FAM]),"all follow-ups excluded")
    recipes=e.models(d,q,tr)
    ab,taxa=s.abundance(d)
    gut=train_score(ab[fit],u.fiber.to_numpy(float),confounders(u,np.ones(len(u),bool)))
    dev=s.training_panel(d.loc[d.role.eq("discovery")]).loc[u.index]
    spec=m.a.profiles(u,dev,m.a.training_score(u,ab[fit]))
    meta=dict(eligible=len(t),fit=len(u),exposure=int(tr.sum()),held=len(held),
              nf=int(held[FAM].nunique()),joint=spec[("lipid","fiber")][-1],
              dietary=e.stamp(recipes),assays=s.fingerprint(spec),
              intestinal=e.stamp({k:np.asarray(v).tolist() for k,v in gut.items()}))
    return recipes["predicted"],taxa,gut,spec,meta,(d,fit,dev)


def prepare():
    co.locked()
    t,family=population()
    cal=schedule(t)
    t=t.join(co.serum_dates())
    actual=(t.y1-t.gut_date).dt.days.between(*fc.LAGS)
    later=pd.concat([z.later for z in cal.values()],axis=1).notna().any(axis=1)
    u=t.loc[actual|later].copy()
    recipe,taxa,model,spec,meta,extra=training(t,family,u)
    u["x_predicted"]=e.predict(u,recipe)
    u["micro"]=m.project(u,taxa,model)
    check(u[["x_predicted","micro"]].notna().all().all(),"measured gut and diet")
    cal={k:v.loc[u.index] for k,v in cal.items()}
    rule=spec[("lipid","fiber")]
    waves=m.paired(u,rule[0])
    dates=[u.y0,u.y1]
    serum={}
    for j,phase in enumerate(("stool","later")):
        ok=dates[j].lt(u.gut_date) if j==0 else actual.loc[u.index]
        serum[phase]=pd.Series(s.score_profile(waves[j],rule)[0],index=u.index).where(ok)
        serum[phase+"_date"]=dates[j].where(serum[phase].notna())
    cal["serum"]=pd.DataFrame(serum,index=u.index)
    return u,cal,meta,(extra,recipe,taxa,model,spec,family)


def locked():
    inputs=prepare()
    info=s.get(OUT/"estimates.json")
    check(info["code"]==sha(Path(__file__)) and inputs[2]==info["meta"],"extended training")
    return inputs


def fit(t,z,k,paired=False,adjustment=None):
    valid=z.later.notna()&z.later_date.notna()
    if paired:
        valid&=z.stool.notna()&z.stool_date.notna()
    if adjustment is not None:
        valid&=np.isfinite(adjustment).all(axis=1)
    w=z.loc[valid]
    v=t.loc[valid].assign(y1=w.later_date)
    g,fam=pd.factorize(v[FAM])
    out=dict(n=len(v),nf=len(fam))
    if len(fam)<MIN:
        return out
    lag=(v.y1-v.gut_date).dt.days
    check(lag.between(*fc.LAGS).all() and (not paired or w.stool_date.lt(v.gut_date).all()),"time order")
    design=m.covariates(v)
    if k in fc.CGM:
        for label in (("stool","later") if paired else ("later",)):
            design=np.column_stack([design,pd.get_dummies(w[label+"_device"],dtype=float)])
    if adjustment is not None:
        design=np.column_stack([design,adjustment[valid]])
    x,u=zscore(clipped(v[["x_predicted","micro"]].to_numpy(float))).T
    y=m.f.measures(w,k,"stool" if paired else "")
    out["days"]=float(lag.median())
    out["tests"]=m.f.series(design,x,u,y,g)
    return out


def contrast(t,cal):
    rows={}
    for k in TARGETS:
        rows[k]={key:fit(t,cal[k],k,key=="paired") for key in ("all","paired")}
    tested=[]
    for v in rows.values():
        for label,terms in (("all",("follow",)),("paired",("conditioned","change"))):
            if "tests" in v[label]:
                tested.extend(v[label]["tests"][key] for key in terms)
    for name,method in (("holm","holm"),("q","bh")):
        for r,value in zip(tested,adjusted([x["joint"] for x in tested],method,3*len(rows)),strict=True):
            r[name]=float(value)
    return rows


def show(rows):
    for k in TARGETS:
        full=rows[k]["all"]
        paired=rows[k]["paired"]
        print(k,audit.show(full["n"]),audit.show(paired["n"]),
              *[np.round([v["ab"],v["joint"],v["holm"],v["q"]],6).tolist()
                for row,label in ((full,"follow"),(paired,"conditioned"),(paired,"change"))
                if "tests" in row for v in [row["tests"][label]]])


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=e.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(e.__file__)),"exposure training method")
    t,cal,meta,_=prepare()
    print("EXTENDED",*(meta[z] for z in ("eligible","fit","exposure","held","nf","joint")),len(TARGETS))
    rows=contrast(t,cal)
    show(rows)
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),meta=meta,rows=rows,
                    forward=sha(Path(m.__file__)),targets=TARGETS))
    print("SERUM EXTENSION VERIFIED",sha(dest))


if __name__=="__main__":
    main()
