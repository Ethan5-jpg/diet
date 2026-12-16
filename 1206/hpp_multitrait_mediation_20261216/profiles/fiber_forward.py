"""Fiber -> gut score -> later phenotype with whole-family training exclusions.

Use one direction trained without any family that contributes a follow-up
outcome. The same person can provide an earlier and a later outcome. Compare
both levels, conditional follow-up and difference per SD of later level.
These post-selection internal analyses are not causal estimates.
    python -B profiles/fiber_forward.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_calendar as fc
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from scores import train_score, apply_score, confounders
from paths import adjusted, many, orthogonal, zscore, clipped

OUT=WORK/"fiber_forward"
STAGES=("prior","follow","conditioned","change")
MIN=100
LOG=("tg","tg_hdl","ggt","alt","nmr_total_tg","nmr_vldl_tg","ag","fat_lean","trunk_limb")


def split(d,cal):
    check(d.index.is_unique and d[FAM].notna().all(),"sample keys")
    any_later=pd.concat([z.later for z in cal.values()],axis=1).notna().any(axis=1)
    check(any_later.index.equals(d.index) and not (any_later&~fc.eligible(d)).any(),"index")
    tr=fc.eligible(d)&d.role.eq("discovery")&~d[FAM].isin(d.loc[any_later,FAM])
    check(not set(d.loc[tr,FAM])&set(d.loc[any_later,FAM]),"family leakage")
    return tr,any_later


def input_data():
    s.check_dirs()
    path=fc.OUT/"estimates.json"
    info=s.get(path)
    check(info["code"]==sha(Path(fc.__file__)),"calendar source")
    d=s.joined()
    cal=fc.calendar(d)
    check({k:fc.summary(d,z) for k,z in cal.items()}==info["counts"],"calendar replay")
    tr,ev=split(d,cal)
    check(d.loc[tr,FAM].nunique()>=500,"training coverage")
    ab,_=s.abundance(d)
    t=d.loc[tr]
    c=confounders(t,np.ones(len(t),bool))
    spec=train_score(ab[tr],t.fiber.to_numpy(float),c)
    d["m_fwd"]=np.nan
    d.loc[ev,"m_fwd"]=apply_score(ab[ev],spec)
    return d,cal,tr,ev,ab,spec


def covariates(t,z,ref=""):
    c=confounders(t,np.ones(len(t),bool))
    timing=[(t.gut_date-t["last"]).dt.days/30,(z.later_date-t.gut_date).dt.days/365]
    if ref:
        timing.append((t.gut_date-z[ref+"_date"]).dt.days/365)
    roles=np.stack([t.role.eq(r).to_numpy(float) for r in s.EVAL],axis=1)
    design=np.column_stack([c,roles,*timing])
    check(np.isfinite(design).all(),"missing dates")
    return design


def measures(z,k,ref=""):
    """Common physical limits for pairs, transformed if indicated, and one SD unit."""
    names=[ref,"later"] if ref else ["later"]
    v=z[names].to_numpy(float)
    if k in LOG:
        check((v>0).all(),"nonpositive value")
        v=np.log(v)
    v=np.clip(v,*np.quantile(v,[.01,.99]))
    scale=v[:,-1].std(ddof=1)
    check(scale>1.e-10,"outcome scale")
    return (v-v.mean(axis=0))/scale


def coefficients(c,x,m,y,g):
    q=orthogonal(c)
    w=many(q,x,m,y,g)
    r={k:float(np.ravel(w[k])[0]) for k in
       ("a","b","ab","total","direct","sa","sb","sab","pa","pb","joint","rho0")}
    r["ci"]=[r["ab"]+j*1.96*r["sab"] for j in (-1,1)]
    check(np.isclose(r["a"]*r["b"],r["ab"]) and
          np.isclose(r["total"],r["direct"]+r["ab"]),"decomposition")
    return r


def series(c,x,m,y,g):
    future=y[:,-1]
    later=coefficients(c,x,m,future,g)
    if y.shape[1]==1:
        return {"follow":later}
    prior=y[:,0]
    old=coefficients(c,x,m,prior,g)
    cond=coefficients(np.column_stack([c,prior]),x,m,future,g)
    delta=coefficients(c,x,m,future-prior,g)
    check(np.isclose(delta["ab"],later["ab"]-old["ab"]),"difference identity")
    return dict(prior=old,follow=later,conditioned=cond,change=delta)


def fitted(d,z,k,ref="",more=None):
    valid=z.later.notna()&d.m_fwd.notna()
    if ref:
        valid &= z[ref].notna()
    if more is not None:
        valid &= np.isfinite(more).all(axis=1)
    t=d.loc[valid]
    g,fam=pd.factorize(t[FAM])
    out=dict(n=len(t),nf=len(fam),tests={})
    if len(fam)<MIN:
        return out
    w=z.loc[valid]
    c=covariates(t,w,ref)
    if more is not None:
        c=np.column_stack([c,clipped(more[valid])])
    if k in fc.CGM:
        for p in ([ref] if ref else [])+["later"]:
            c=np.column_stack([c,pd.get_dummies(w[p+"_device"],dtype=float)])
    x,m=zscore(clipped(t[["fiber","m_fwd"]].to_numpy(float))).T
    y=measures(w,k,ref)
    out["tests"]=series(c,x,m,y,g)
    out["lag"]=float((w.later_date-t.gut_date).dt.days.median())
    if ref:
        out["repeat"]=float(np.corrcoef(y.T)[0,1])
    return out


def screen(d,cal):
    ans={ref:{k:fitted(d,v,k,ref) for k,v in cal.items()} for ref in ("",*fc.PRE)}
    all_tests=[test for items in ans.values() for info in items.values() for test in info["tests"].values()]
    size=len(cal)*(1+len(fc.PRE)*len(STAGES))
    for correction in ("holm","bh"):
        adj=adjusted([k["joint"] for k in all_tests],method=correction,size=size)
        for test,p in zip(all_tests,adj,strict=True):
            test[correction]=float(p)
    return {ref or "unpaired":item for ref,item in ans.items()},size,len(all_tests)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    d,cal,tr,ev,_,spec=input_data()
    stats=dict(training=int(tr.sum()),families=int(d.loc[tr,FAM].nunique()),
               taxa=len(spec["sel"]),evaluation=int(ev.sum()))
    print("FAMILY HOLDOUT",stats)
    res,size,n=screen(d,cal)
    print("ALL",size,"estimable",n)
    hits=[]
    for label,panel in res.items():
        for k,r in panel.items():
            for clock,test in r["tests"].items():
                if test["holm"]<.05:
                    hits.append((label,k,clock))
            if not r["tests"]:
                continue
            print(label,k,r["n"]," ".join("%+.4f/%.4g"%(v["ab"],v["holm"]) for v in r["tests"].values()))
    print("HOLM",len(hits))
    for clock in STAGES:
        print(clock,[k+"."+n for k,n,c in hits if c==clock])
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(fc.OUT/"estimates.json"),
                    **stats,estimable=n,planned=size,panels=res))
    print("FORWARD VERIFIED",sha(dest))


if __name__=="__main__":
    main()
