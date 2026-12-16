"""Two-sample transport from measured food diaries to the paired serum cohort.

Estimate the first path in independent families with prospectively recorded
diet and stool. The second path uses actual repeated serum measurements.
Calibrate reported fibre conditional on both the food proxy and the microbial
score using the diary panel. This relies on the transfer of the conditional
diet model and an exclusion restriction for the food questions. Separate
from the within-panel proxy analysis. No substitution of post-blood diaries.
    python -B profiles/serum_diaries.py
"""
import os
from pathlib import Path
import sweep as s
import serum_forward as m
import serum_intervals as b
import serum_cohort as co
import serum_exposure as e
import numpy as np
import pandas as pd
from scores import apply_score
from inventory import KEY, PID, FAM, read, raw, date, WORK, check, sha, write
from paths import clipped, orthogonal

OUT=WORK/"serum_diaries"
SEED=784109
DRAWS=4999
UNIT=5.


def baseline(t,recipe):
    cols=recipe[0]
    keys=[k.split(":",1)[1] for k in cols]
    v=co.baseline(read(raw("lipid"),KEY+["collection_date"]+keys,t))
    z=v.loc[~v.duplicated(PID,keep=False)].set_index(PID).reindex(t.index)
    score=s.score_profile(z[keys].astype(float).add_prefix("lipid:"),recipe)[0]
    return pd.Series(score,index=t.index).where(date(z.collection_date).lt(t.gut_date))


def validation(parts):
    d,q,train,ev,recipes,family,taxa,gut,spec,fit=parts
    blocked=family.loc[d.index[fit|train]]
    ok=ev&~family.loc[d.index].isin(blocked).to_numpy()
    v=d.loc[ok].copy()
    v[FAM]=family.loc[v.index]
    check(co.fc.eligible(v).all(),"ordered diary")
    v["x_predicted"]=e.predict(q.loc[ok],recipes["predicted"])
    ab,names=s.abundance(d)
    check(names==taxa,"gut fields")
    v["micro"]=apply_score(ab[ok],gut)
    v["serum0"]=baseline(v,spec[("lipid","fiber")])
    check(v[["micro","fiber","x_predicted"]].notna().all().all(),"validation rows")
    return v


def design(v):
    age=(v.age_calendar_years.to_numpy(float)-50.)/10.
    sex=v.sex_code.to_numpy(float)
    year=(v.gut_date-pd.Timestamp("2019-01-01")).dt.days.to_numpy(float)/365.25
    c=np.column_stack([np.ones(len(v)),age,age**2,sex,sex*age,year,np.sin(2*np.pi*year),np.cos(2*np.pi*year)])
    check(np.isfinite(c).all(),"shared confounders")
    return c


def source(c,data):
    # M remains on the scale of the fixed training projection in both panels.
    q=orthogonal(c)
    v=data-q@(q.T@data)
    x,w,u=v.T
    alpha=x@u/(x@x)
    proxy=w@u/(w@w)
    gw,gu=np.linalg.lstsq(v[:,1:],x,rcond=None)[0]
    check(gw>.05,"weak conditional calibration")
    return alpha,proxy,gw,gu


def target(c,v,src):
    alpha,proxy,gw,gu=src
    q=orthogonal(c)
    r=v-q@(q.T@v)
    cw,bw=np.linalg.lstsq(r[:,:2],r[:,2],rcond=None)[0]
    # If E(X|W,M,C) is linear, beta_W=direct*gw and beta_M=b+direct*gu.
    direct=cw/gw
    beta=bw-direct*gu
    return dict(a=alpha,proxy_a=proxy,calibration=gw,m_coef=gu,relative=gu/gw,
                direct=direct,b_obs=bw,b=beta,ab_raw=alpha*bw,ab=alpha*beta,
                proxy_observed=r[:,0]@r[:,1]/(r[:,0]@r[:,0]))


def estimate(donor,receiver):
    c,data,prior=donor
    h,obs,y=receiver
    y=m.scaled(y)
    full=source(c,data)
    matched=np.isfinite(prior)
    check(matched.sum()>=200,"measured starting serum samples")
    given=source(np.column_stack([c[matched],prior[matched]]),data[matched])
    fit={"follow":target(h,np.column_stack([obs,y[:,1]]),full),
         "conditioned":target(np.column_stack([h,y[:,0]]),np.column_stack([obs,y[:,1]]),given),
         "change":target(h,np.column_stack([obs,y[:,1]-y[:,0]]),full)}
    out={k+"."+key:value for k,r in fit.items() for key,value in r.items()}
    out["outcome_adjusted"]=fit["follow"]["a"]*fit["conditioned"]["b"]
    return out


def arrays(v,t):
    check(not set(v[FAM])&set(t[FAM]),"validation and outcome overlap")
    c=design(v)
    h=m.covariates(t)
    check(np.allclose(h[:,:-1],design(t)),"common adjustment")
    data=v[["fiber","x_predicted","micro"]].to_numpy(float,copy=True)
    data[:,0]=clipped(data[:,0])
    data[:,:2]/=UNIT
    w=t[["x_predicted","micro"]].to_numpy(float,copy=True)
    w[:,0]/=UNIT
    donor=c,data,v.serum0.to_numpy(float)
    receiver=h,w,t[["serum0","serum1"]].to_numpy(float)
    return donor,receiver


def transport(v,t,draws=DRAWS):
    donor,receiver=arrays(v,t)
    a,g=[pd.factorize(w[FAM])[0] for w in (v,t)]
    dist=b.resampler(a),b.resampler(g)
    point=estimate(donor,receiver)
    rng=np.random.default_rng(SEED)
    cube=np.empty((draws,len(point)))
    for j in range(draws):
        i,k=[draw(rng) for draw in dist]
        z=estimate([u[i] for u in donor],[u[k] for u in receiver])
        cube[j]=list(z.values())
    return b.summary(point,cube)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=b.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(b.__file__)),"bootstrap method")
    t,_,_,parts=m.locked()
    v=validation(parts)
    t=t.loc[m.selected(t)]
    sizes=[len(v),int(v[FAM].nunique()),int(v.serum0.notna().sum()),len(t),int(t[FAM].nunique())]
    print("VALIDATION",sizes,DRAWS)
    stats=transport(v,t)
    separate={k:estimate(*arrays(v.loc[v.role.eq(k)],t)) for k in s.EVAL}
    for k,r in stats.items():
        print(k,round(r["value"],6),np.round(r["limits"],6),r["positive"])
    for k,r in separate.items():
        print(k,*(round(r[z],6) for z in ("follow.a","follow.ab","conditioned.ab","change.ab")))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),sizes=sizes,stats=stats,
                    separate=separate,draws=DRAWS,seed=SEED,unit=UNIT))
    print("SERUM DIARY TRANSPORT VERIFIED",sha(dest))


if __name__=="__main__":
    main()
