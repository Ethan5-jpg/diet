"""Check timing, baseline covariates and exposure coding in the paired serum study.

These are correlated, exploratory tests of the same model. The core panel,
its attenuation after adjustment and the full grid are retained without
choosing the model with the smallest p-value.
    python -B profiles/serum_sensitivity.py
"""
from pathlib import Path
import os
import sweep as s
import serum_forward as m
import serum_intervals as b
import serum_cohort as co
import numpy as np
import pandas as pd
import layers as l
import phenotypes as p
from features import SMOKE, ALCOHOL
from inventory import PID, FAM, WORK, check, sha, write
from paths import clipped, zscore, orthogonal, adjusted


OUT=WORK/"serum_sensitivity"


def enrich(t):
    data,fields=p.read_clinical(t,"anthropometrics")
    v=data.loc[data.research_stage.eq(co.FIRST)]
    a=p.distinct(v,PID,fields+["date"]).reindex(t.index)
    valid=a.date.lt(t.gut_date)&(t.gut_date-a.date).dt.days.le(365)
    z=t.join(a[["bmi","waist","height","hip"]].where(valid,axis=0))
    return z.join(l.lifestyle(t))


SIZE=["bmi","waist","height"]
RISK=["ls0","ls1","ls3","edu_1","rx_record","rx_lipids"]
DRAWS=2999
SEED=755401


def habits(t):
    smoke=t[SMOKE].astype("string").fillna("missing")
    alcohol=t[ALCOHOL].astype("string").fillna("missing")
    return np.column_stack([smoke.ne("No").to_numpy(float),
                            alcohol.eq("Never").to_numpy(float),
                            alcohol.str.contains("week|daily",case=False).to_numpy(float),
                            t[RISK].to_numpy(float)])


def designs(t):
    c=m.covariates(t)
    risk=habits(t)
    size=zscore(clipped(t[SIZE].to_numpy(float)))
    timing=np.column_stack([(t.gut_date-t.y0).dt.days/30.,(t.gut_date-t.question).dt.days/30.,
                            t.cover0,t.cover1])
    fully=np.column_stack([c,risk,size])
    return dict(basic=c,minimal=c[:,:4],risk=np.column_stack([c,risk]),
                size=np.column_stack([c,size]),combined=fully,
                duration_coverage=np.column_stack([c,timing]),
                combined_timing=np.column_stack([fully,timing]))


def restrictions(t):
    return {"question_first":t.question.lt(t.y0),"lead30":(t.gut_date-t.question).dt.days.ge(30),
            "all_items":t.nfood.eq(len(co.FOODS)),"unchanged":t[co.STABLE].eq(0),
            "no_lipid_record":t.rx_lipids.eq(0),"lag_18_30m":(t.y1-t.gut_date).dt.days.between(548,913)}


def test(t,c,exposure="predicted",kind="raw"):
    g,fam=pd.factorize(t[FAM])
    out=dict(n=len(t),nf=len(fam))
    if len(fam)<m.MIN:
        return out
    v=t[["x_"+exposure,"micro","serum0","serum1"]].to_numpy(float)
    check(np.isfinite(v).all() and np.isfinite(c).all(),"complete model")
    x,u=zscore(clipped(v[:,:2])).T
    y=m.scaled(v[:,2:])
    if kind=="rank":
        z=zscore(pd.DataFrame(v).rank().to_numpy())
        x,u=z[:,:2].T
        y=z[:,2:]
    elif kind=="unclipped":
        x,u=zscore(v[:,:2]).T
        y=(v[:,2:]-v[:,2:].mean(axis=0))/v[:,3].std(ddof=1)
    else:
        check(kind=="raw","analysis scale")
    r=m.f.series(c,x,u,y,g)
    out.update(tests=r,rank=orthogonal(c).shape[1],outcome_adjusted=r["follow"]["a"]*r["conditioned"]["b"])
    return out


def stability(t,c):
    v=t[["x_predicted","micro","serum0","serum1"]].to_numpy(float)
    g,fam=pd.factorize(t[FAM])
    sample=b.resampler(g)
    rng=np.random.default_rng(SEED)
    base=b.effects(c,v)
    boot=np.empty((DRAWS,len(base)))
    leave=np.empty((len(fam),len(base)))
    for z in range(DRAWS):
        i=sample(rng)
        boot[z]=list(b.effects(c[i],v[i]).values())
    for z in range(len(fam)):
        i=g!=z
        leave[z]=list(b.effects(c[i],v[i]).values())
    out=b.summary(base,boot)
    for a,r in zip(out.values(),leave.T,strict=True):
        a["leave_one_family"]=[float(r.min()),float(r.max())]
    return out


def grid(t):
    d=designs(t)
    rows={k:test(t,c) for k,c in d.items()}
    for k,w in restrictions(t).items():
        pick=w.fillna(False).to_numpy(bool)
        rows[k]=test(t.loc[pick],d["basic"][pick])
    for k in m.e.MEASURES[1:]:
        rows[k]=test(t,d["basic"],k)
    for k in ("rank","unclipped"):
        rows[k]=test(t,d["basic"],kind=k)
    terms=[r["tests"][k] for r in rows.values() if "tests" in r for k in m.TESTS]
    for r,ph in zip(terms,adjusted([r["joint"] for r in terms],size=len(rows)*3)):
        r["holm_grid"]=float(ph)
    for k,r in rows.items():
        if "tests" not in r:
            print(k,"INSUFFICIENT")
            continue
        z=r["tests"]
        print(k,r["n"],r["nf"],r["rank"],
              *(round(z[v][h],6) for v in ("follow","conditioned") for h in ("a","b","ab","joint","holm_grid")),
              round(r["outcome_adjusted"],6),round(z["change"]["ab"],6))
    return rows,d


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=b.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(b.__file__)),"intervals")
    t=m.locked()[0]
    v=enrich(t.loc[m.selected(t)])
    valid=v[SIZE].notna().all(axis=1)
    print("COVARIATES",len(v),int(valid.sum()))
    v=v.loc[valid]
    rows,d=grid(v)
    stats={}
    for k in ("basic","risk","combined"):
        stats[k]=stability(v,d[k])
        for term in ("follow","conditioned","outcome_adjusted","change"):
            r=stats[k][term]
            print("SENS",k,term,np.round(r["limits"],6),np.round(r["leave_one_family"],6))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),models=rows,
                    draws=DRAWS,seed=SEED,stability=stats))
    print("SERUM SENSITIVITY VERIFIED",sha(dest))


if __name__=="__main__":
    main()
