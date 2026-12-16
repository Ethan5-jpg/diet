"""Temporal test using measured serum lipidomics in both waves.

Freeze the previous training algorithm and remove all repeat-serum families
before recalibration. The primary outcome is the held-out later level.
Two additional tests condition on the actual first draw or use the change.
Apply Holm to these three path tests. The old level is a timing comparator.
Predicted dietary fibre is never replaced with a later diary. Inference is
conditional on the fitted directions, with family clusters in the test panel.
    python -B profiles/serum_forward.py
"""
import os
from pathlib import Path
import sweep as s
import serum_cohort as co
import serum_exposure as e
import fiber_forward as f
import fiber_anchor as a
import numpy as np
import pandas as pd
from inventory import (WORK, KEY, PID, FAM, PROJECT, W20, raw, read, date, samples,
                       shared, check, sha, write)
from scores import train_score, apply_score, confounders
from paths import adjusted, clipped, zscore

OUT=WORK/"serum_forward"
TESTS=("follow","conditioned","change")
MIN=60


def fit_data(d,t,family):
    cal=co.fc.calendar(d)
    info=s.get(co.fc.OUT/"estimates.json")
    check({k:co.fc.summary(d,z) for k,z in cal.items()}==info["counts"],"training calendar")
    tr,_=f.split(d,cal)
    ban=co.excluded(d,t,family)
    fit=tr&~ban
    u=d.loc[fit]
    check(not set(family.loc[u.index])&set(family.loc[t.index]),"family overlap")
    ab,taxa=s.abundance(d)
    ab=ab[fit]
    y=s.training_panel(d.loc[d.role.eq("discovery")]).loc[u.index]
    gut=train_score(ab,u.fiber.to_numpy(float),confounders(u,np.ones(len(u),bool)))
    spec=a.profiles(u,y,a.training_score(u,ab))
    return taxa,gut,spec,fit


def stool(t,taxa,stage=co.FIRST):
    col="gut_date" if stage==co.FIRST else "gut2_date"
    v=t.loc[t[col].notna()]
    people=v[KEY].reset_index(drop=True).assign(research_stage=stage)
    r=samples(people)
    keys=KEY+["sample_id"]
    reg=r.loc[r.site.eq("gut"),keys+["mdate"]]
    source=shared("gut_selected_abundance")
    receipt=PROJECT/f"data_qc/{W20}/access_receipts/005.json"
    check(s.get(receipt)["source_sha256"]==sha(source),"gut source")
    z=read(source,keys+["site"]+taxa,people)
    z=reg.merge(z,on=keys,validate="one_to_one").set_index(PID).reindex(v.index)
    check(z.site.eq("gut").all() and z.mdate.eq(v[col]).all(),"verified gut samples")
    ab=z[taxa].to_numpy(float)
    check(np.isfinite(ab).all() and (ab>=0).all() and
          np.allclose(ab.sum(1),1,atol=.001,rtol=0),"gut coverage")
    return ab/ab.sum(1,keepdims=True),z.index


def project(t,taxa,gut,stage=co.FIRST):
    ab,ix=stool(t,taxa,stage)
    return pd.Series(apply_score(ab,gut),index=ix).reindex(t.index)


def paired(t,cols):
    check(all(k.startswith("lipid:") for k in cols),"serum names")
    keys=[k.split(":",1)[1] for k in cols]
    rows=read(raw("lipid"),KEY+["collection_date"]+keys,t)
    rows=rows.loc[rows.cohort.eq("10k")]
    waves=[]
    for y,stage in [("y0",co.FIRST),("y1",co.AWAY)]:
        q=rows.loc[rows.research_stage.eq(stage)]
        v=q.loc[~q.duplicated(PID,keep=False)].set_index(PID).reindex(t.index)
        check((date(v.collection_date).eq(t[y])|t[y].isna()).all(),"serum visit")
        r=v[keys].astype(float).add_prefix("lipid:")
        r=r.where(np.isfinite(r))
        r.loc[t[y].isna()]=np.nan
        waves.append(r)
    return waves


def panel():
    t,family,d,q,train,ev,recipes=e.locked()
    for k,rule in recipes.items():
        t["x_"+k]=e.predict(t,rule)
    taxa,gut,spec,fit=fit_data(d,t,family)
    t["micro"]=project(t,taxa,gut)
    rule=spec[("lipid","fiber")]
    waves=paired(t,rule[0])
    for j,w in enumerate(waves):
        t["serum"+str(j)],t["cover"+str(j)]=s.score_profile(w,rule)
    meta=dict(direction=s.fingerprint(spec),training=int(fit.sum()),joint_training=rule[-1],
              fields=len(rule[0]),taxa=len(gut["sel"]),
              micro=e.stamp({k:np.asarray(v).tolist() for k,v in gut.items()}))
    return t,waves,meta,(d,q,train,ev,recipes,family,taxa,gut,spec,fit)


def locked():
    result=panel()
    obj=s.get(OUT/"estimates.json")
    check(obj["code"]==sha(Path(__file__)) and obj["meta"]==result[2],"fixed directions")
    return result


def covariates(t):
    age=(t.age_calendar_years.to_numpy(float)-50.)/10.
    sex=t.sex_code.to_numpy(float)
    year=(t.gut_date-pd.Timestamp("2019-01-01")).dt.days.to_numpy(float)/365.25
    lag=(t.y1-t.gut_date).dt.days.to_numpy(float)/365.25
    c=np.column_stack([np.ones(len(t)),age,age**2,sex,sex*age,year,np.sin(2*np.pi*year),
                       np.cos(2*np.pi*year),lag])
    check(np.isfinite(c).all(),"time covariates")
    return c


def selected(t):
    return co.clock(t)["ordered"]&t[["x_predicted","micro","serum0","serum1"]].notna().all(axis=1)


def scaled(v):
    q=np.clip(v,*np.quantile(v,[.01,.99]))
    sd=q[:,-1].std(ddof=1)
    check(sd>1.e-10,"repeated serum score")
    return (q-q.mean(axis=0))/sd


def estimate(t):
    g,fam=pd.factorize(t[FAM])
    result=dict(n=len(t),families=len(fam))
    if len(fam)<MIN:
        return result
    x,m=zscore(clipped(t[["x_predicted","micro"]].to_numpy(float))).T
    y=scaled(t[["serum0","serum1"]].to_numpy(float))
    result["tests"]=tests=f.series(covariates(t),x,m,y,g)
    for k,p in zip(TESTS,adjusted([tests[k]["joint"] for k in TESTS])):
        tests[k]["holm"]=float(p)
    result["retest"]=float(np.corrcoef(y.T)[0,1])
    result["days"]=float((t.y1-t.gut_date).dt.days.median())
    return result


def inspection(t,waves,recipe):
    cols,(lo,hi,_,_),_,_=recipe
    out=[]
    for j,w in enumerate(waves):
        v=w[cols].to_numpy(float)
        y=t["serum"+str(j)]
        out.append(dict(n=int(y.notna().sum()),coverage=float(t["cover"+str(j)].median()),
                        clipped=float(((v<lo)|(v>hi)).sum()/np.isfinite(v).sum()),
                        mean=float(y.mean()),sd=float(y.std())))
    return out


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=e.OUT/"estimates.json"
    t,waves,meta,parts=panel()
    recipe=parts[-2][("lipid","fiber")]
    quality=inspection(t,waves,recipe)
    print("FIT",meta["training"],meta["joint_training"],meta["taxa"],meta["fields"])
    print("WAVES",quality)
    result=estimate(t.loc[selected(t)])
    print("PAIRED",{k:v for k,v in result.items() if k!="tests"})
    for k,r in result.get("tests",{}).items():
        print(k,*(round(r[key],6) for key in ("a","b","ab","total","direct","pa","pb","joint","sab")),
              round(r.get("holm",1.),6))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),meta=meta,quality=quality,
                    anchor=sha(a.OUT/"estimates.json"),forward=sha(f.OUT/"estimates.json"),result=result))
    print("SERUM FORWARD VERIFIED",sha(dest))


if __name__=="__main__":
    main()
