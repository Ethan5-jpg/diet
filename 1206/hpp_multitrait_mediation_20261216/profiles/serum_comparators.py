"""Benchmark the follow-up serum signal on the same people.

Use the first observation 90-1095 days after stool for clinical markers.
Early CGM ends before the first stool, and cannot be a prospective outcome.
Use the locked multivariate CGM direction and device adjustment. All score
comparisons are paired with family resampling and show their outcome dates.
    python -B profiles/serum_comparators.py
"""
import os
from pathlib import Path
import sweep as s
import serum_forward as m
import serum_intervals as b
import serum_sensitivity as sen
import fiber_calendar as fc
import fiber_assay_dates as audit
import numpy as np
import pandas as pd
from inventory import PID, FAM, WORK, check, write, sha
from paths import adjusted, clipped, zscore, many, orthogonal

OUT=WORK/"serum_comparators"
DRAWS=4999
SEED=804511
CLINICAL=("waist","bmi","sos","fatmass","fat_lean","pctfat","vat","lean","tg","hdl","ldl",
          "tg_hdl","nonhdl","hba1c","glu","alt","ggt","sbp","dbp","pulse","imt","sleep_hr","grip")
LOG=("fat_lean","tg","tg_hdl","alt","ggt")
PAIRS=("earlier_cgm","fat_lean","pctfat","waist","sos","tg")


def closest(t,z,k):
    d=z.loc[np.isfinite(z[k])&z.date.notna(),[PID,"date",k]]
    check(not d.duplicated([PID,"date"]).any(),"ambiguous measurement")
    days=(d.date-d[PID].map(t.gut_date)).dt.days
    y=d.loc[days.between(*fc.LAGS)].sort_values("date").drop_duplicates(PID)
    w=y.set_index(PID).reindex(t.index)
    value=w[k].astype(float)
    if k in LOG:
        value=np.log(value.where(value.gt(0)))
    return value,w.date


def glucose(t,recipe):
    events,keys=audit.glucose(t,recipe[0])
    keep=events.end.lt(events[PID].map(t.gut_date))&events.begin.le(events.end)
    z=events.loc[keep].sort_values("end").drop_duplicates(PID,keep="last").set_index(PID).reindex(t.index)
    rename={k.split(":",1)[1]:k for k in recipe[0] if ":" in k}
    obs=z[keys].rename(columns=rename)
    value,coverage=s.score_profile(obs,recipe)
    return pd.DataFrame(dict(earlier_cgm=value,earlier_mean=z.meanCGM,device=z.device,
                             cgm_end=z.end,frac=coverage),index=t.index)


def panel(t,recipe):
    v=sen.enrich(t)
    z=glucose(t,recipe)
    v=v.join(z)
    values={"serum":v.serum1,"earlier_cgm":v.earlier_cgm,"earlier_mean":v.earlier_mean}
    when={"serum":v.y1,"earlier_cgm":v.cgm_end,"earlier_mean":v.cgm_end}
    for frame,names in fc.tables(v):
        for k in names:
            if k in CLINICAL:
                values[k],when[k]=closest(v,frame,k)
    check(set(CLINICAL)<=set(values),"outcome panel")
    return v,pd.DataFrame(values),pd.DataFrame(when)


def controls(t,has_glucose=False,full=False):
    c=m.covariates(t)
    if has_glucose:
        c=np.column_stack([c,pd.get_dummies(t.device,dtype=float),t.frac])
    if full:
        c=np.column_stack([c,sen.habits(t),clipped(t[sen.SIZE].to_numpy(float))])
    check(np.isfinite(c).all(),"adjustment rows")
    return c


def window(t,y,dates,k):
    valid=y[k].notna()&dates[k].notna()
    u=t.loc[valid]
    g,fam=pd.factorize(u[FAM])
    result=dict(n=len(u),nf=len(fam))
    if len(fam)<m.MIN:
        return result
    c=controls(u,k.startswith("earlier_"))
    x,z=zscore(clipped(u[["x_predicted","micro"]].to_numpy(float))).T
    val=zscore(clipped(y.loc[valid,k].to_numpy(float)))
    r=m.f.coefficients(c,x,z,val,g)
    when=dates.loc[valid,k]
    lag=(when-u.gut_date).dt.days
    check(lag.lt(0).all() if k.startswith("earlier_") else lag.between(*fc.LAGS).all(),"benchmark times")
    result.update(stats=r,days=float(lag.median()),same=int(when.eq(u.y1).sum()))
    return result


def product(c,v):
    q=orthogonal(c)
    w=zscore(clipped(v))
    r=w-q@(q.T@w)
    x,u=r[:,:2].T
    a=u@x/(x@x)
    z=u-x*a
    return a*(z@r[:,2:])/(z@z)


def compare(t,y,labels,full=False,draws=DRAWS):
    use=y[labels].notna().all(axis=1)
    if full:
        use &= t[sen.SIZE].notna().all(axis=1)
    u=t.loc[use]
    g,fam=pd.factorize(u[FAM])
    out=dict(n=len(u),nf=len(fam),labels=labels)
    if len(fam)<m.MIN:
        return out
    data=np.column_stack([u.x_predicted,u.micro,y.loc[use,labels]])
    c=controls(u,"earlier_cgm" in labels,full)
    def one(ix):
        v=product(c[ix],data[ix])
        return np.r_[v,abs(v[0])-np.abs(v[1:])]
    rng=np.random.default_rng(SEED)
    sample=b.resampler(g)
    point=one(np.arange(len(u)))
    values=np.array([one(sample(rng)) for _ in range(draws)])
    keys=labels+["above_"+k for k in labels[1:]]
    out["stats"]=b.summary(dict(zip(keys,point,strict=True)),values)
    for j,k in enumerate(keys):
        # Simultaneous Bonferroni ranges over all paired magnitude contrasts.
        alpha=.025/(2*len(PAIRS)+4)
        out["stats"][k]["sim"]=np.quantile(values[:,j],[alpha,1-alpha]).tolist()
    return out


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=m.OUT/"estimates.json"
    t,_,_,parts=m.locked()
    u,y,dates=panel(t.loc[m.selected(t)],parts[-2][("cgm","fiber")])
    page={k:window(u,y,dates,k) for k in y}
    tests=[w["stats"] for w in page.values() if "stats" in w]
    for r,h in zip(tests,adjusted([w["joint"] for w in tests],size=len(page))):
        r["holm"]=float(h)
    for k,w in page.items():
        if "stats" not in w:
            print(k,"low support")
            continue
        print(k,w["n"],w["days"],audit.show(w["same"]),
              *(round(w["stats"][v],6) for v in ("a","b","ab","joint","holm")))
    comparisons={}
    for k in (*PAIRS,"trio"):
        labels=["serum",k] if k!="trio" else ["serum","earlier_cgm","fat_lean"]
        for full in (False,True):
            key=k+("_adjusted" if full else "_basic")
            w=compare(u,y,labels,full)
            comparisons[key]=w
            if "stats" in w:
                print(key,w["n"],[round(w["stats"][z]["value"],5) for z in labels],
                      *[np.round(w["stats"]["above_"+z]["limits"],5) for z in labels[1:]])
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),outcomes=page,paired=comparisons,
                    controls=sha(Path(sen.__file__)),intervals=sha(Path(b.__file__)),
                    draws=DRAWS,seed=SEED))
    print("SERUM COMPARATORS VERIFIED",sha(dest))


if __name__=="__main__":
    main()
