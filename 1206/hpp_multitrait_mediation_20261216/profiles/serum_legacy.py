"""Project the original diary study's frozen directions on survey-only families.

Verify the original serum fingerprint before scoring either visit. Exclude
families with any earlier diary-eligible member, even if that member was not
used to fit the directions. Apply the fixed food-only proxy. Compare with
the repeat-serum-excluded fit on the same people. The test panel overlaps
the main survey analysis and is not an independent confirmation of it.
    python -B profiles/serum_legacy.py
"""
import os
from pathlib import Path
import sweep as s
import serum_sensitivity as a
import serum_forward as m
import serum_intervals as b
import numpy as np
import pandas as pd
from inventory import WORK, FAM, check, sha, write
from paths import adjusted

OUT=WORK/"serum_legacy"
DRAWS=4999
SEED=946207
SCENARIOS=("basic","combined")


def reconstruct(d,ab):
    calendar=m.co.fc.calendar(d)
    fit,_=m.f.split(d,calendar)
    u=d.loc[fit]
    x=ab[fit]
    gut=m.train_score(x,u.fiber.to_numpy(float),m.confounders(u,np.ones(len(u),bool)))
    y=s.training_panel(d.loc[d.role.eq("discovery")]).loc[u.index]
    spec=m.a.profiles(u,y,m.a.training_score(u,x))
    ref=s.get(m.a.OUT/"estimates.json")
    check(sha(Path(m.a.__file__))==ref["code"] and
          s.fingerprint(spec)==ref["training"]["hash"],"original direction")
    return fit,gut,spec[("lipid","fiber")]


def prepare():
    t,_,_,parts=m.locked()
    d,_,tr,_,_,groups,taxa=parts[:7]
    ab,names=s.abundance(d)
    check(taxa==names,"column match")
    fit,gut,old=reconstruct(d,ab)
    previous=groups.loc[d.index[m.co.fc.eligible(d)]]
    select=m.selected(t)&~t[FAM].isin(previous)
    v=a.enrich(t.loc[select]).dropna(subset=a.SIZE)
    check(not set(groups.loc[d.index[fit|tr]])&set(v[FAM]),"family exclusion")
    u=v.copy()
    u["micro"]=m.project(u,taxa,gut)
    assays=m.paired(v,old[0])
    for j,frame in enumerate(assays):
        u["serum"+str(j)],u["cover"+str(j)]=s.score_profile(frame,old)
    keep=m.selected(u)
    v=v.loc[keep]
    u=u.loc[keep]
    check(v.index.equals(u.index) and v[FAM].nunique()>=m.MIN,"same rows")
    corr={k:float(v[k].corr(u[k])) for k in ("micro","serum0","serum1")}
    meta=dict(training=int(fit.sum()),serum=old[-1],fields=len(old[0]),n=len(v),
              nf=int(v[FAM].nunique()),days=float((v.y1-v.gut_date).dt.days.median()),correlation=corr)
    return u,v,meta


def compare(c,old,current):
    base=b.effects(c,old)
    cmp=b.effects(c,current)
    out={}
    for k in ("prior","follow","conditioned","outcome_adjusted","change"):
        out[k]=base[k]
        out["difference_"+k]=base[k]-cmp[k]
    return out


def boot(c,v,w,g,draws=DRAWS):
    draw=b.resampler(g)
    point=compare(c,v,w)
    mat=np.empty((draws,len(point)))
    rng=np.random.default_rng(SEED)
    for j in range(draws):
        i=draw(rng)
        mat[j]=list(compare(c[i],v[i],w[i]).values())
    return b.summary(point,mat)


def estimate(u,v):
    fields=["x_predicted","micro","serum0","serum1"]
    g=pd.factorize(v[FAM])[0]
    c=a.designs(v)
    rows={}
    for key in SCENARIOS:
        report=a.test(u,c[key])
        stats=boot(c[key],u[fields].to_numpy(float),v[fields].to_numpy(float),g)
        for k in m.TESTS:
            check(np.isclose(stats[k]["value"],report["tests"][k]["ab"]),"path agreement")
        rows[key]=dict(report=report,stats=stats)
    tests=[r["report"]["tests"][k] for r in rows.values() for k in m.TESTS]
    for z,p in zip(tests,adjusted([x["joint"] for x in tests]),strict=True):
        z["holm"]=float(p)
    return rows


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=m.OUT/"estimates.json"
    u,v,meta=prepare()
    print("FROZEN",meta)
    rows=estimate(u,v)
    for key,r in rows.items():
        for k,z in r["stats"].items():
            w=r["report"]["tests"].get(k,{})
            print(key,k,round(z["value"],6),np.round(z["limits"],6),
                  *(round(w[t],6) for t in ("a","b","joint","holm") if t in w))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),legacy=sha(m.a.OUT/"estimates.json"),
                    intervals=sha(Path(b.__file__)),seed=SEED,draws=DRAWS,rows=rows,meta=meta))
    print("SERUM LEGACY VERIFIED",sha(dest))


if __name__=="__main__":
    main()
