"""Distinguish later DXA fat/lean balance from overall tissue size.

Use the same exams and the same scaling across signed contrasts. Compare all
eligible later exams with two nested paired samples. Earlier body size alone
does not identify change in composition. A ratio and percent body fat largely
measure the same contrast and are not independent replications.
    python -B profiles/fiber_partition.py
"""
from pathlib import Path
import os
import math
import sweep as s
import fiber_anchor as anchor
import fiber_forward as f
import numpy as np
import pandas as pd
from inventory import WORK, FAM, check, sha, write
from paths import adjusted, clipped, zscore, many, orthogonal

OUT=WORK/"fiber_partition"
MEASURES=("fatmass","lean","pctfat")
Y=("log_fat","log_lean","log_ratio","log_size","pctfat")
GROUPS=("all","discovery","heldouts","reserved","outside","sex_lower","sex_upper")
BASE=("bmi","waist","hip","height")
NUT=[k for k in s.NUTRIENTS if k!="fiber"]


def support(d,cal,ref=""):
    phase=ref or "stool"
    take=d.m_fwd.notna()&d[s.NUTRIENTS+s.BEHAV+s.MED].notna().all(axis=1)
    for p in ["later"]+([ref] if ref else []):
        day=cal["fatmass"][p+"_date"]
        for k in MEASURES:
            take &= cal[k][p].gt(0)&cal[k][p+"_date"].eq(day)
    for k in BASE:
        take &= anchor.before(d,d["base_"+k+"_date"],phase)&d["base_"+k].gt(0)
    return take


def members(d):
    codes=sorted(d.sex_code.dropna().unique())
    check(len(codes)==2,"sex variable")
    groups=[d.role.notna(),d.role.eq("discovery"),d.role.isin(s.EVAL),
            *[d.role.eq(k) for k in s.EVAL],*[d.sex_code.eq(v) for v in codes]]
    return dict(zip(GROUPS,groups,strict=True))


def components(values):
    """Clip each physical measurement once on combined wave support, never the log ratio."""
    check(np.min(values)>0 and values.shape[1]==3,"invalid DXA")
    fat,lean,share=values.T
    theory=100*fat/(fat+lean)
    raw=share if np.median(share)>1 else share*100
    agreement=float(np.median(abs(theory-raw)))
    # Scalar libm avoids address-dependent vector tails on nonaligned subgroups.
    u,v,pct=clipped(np.column_stack([[math.log(x) for x in fat],[math.log(x) for x in lean],raw])).T
    total=np.fromiter((math.log(math.exp(x)+math.exp(y)) for x,y in zip(u,v,strict=True)),float)
    return np.column_stack([u,v,u-v,total,pct]),agreement


def terms(t,z,ref):
    basic=f.covariates(t,z,ref)
    size=zscore(clipped(t[["base_"+k for k in BASE]].to_numpy(float)))
    sex=t.sex_code.to_numpy(float)[:,None]
    anth=np.column_stack([size,size**2,size*sex])
    full=np.column_stack([anth,clipped(t[NUT].to_numpy(float)),t[s.MED+s.BEHAV].to_numpy(float)])
    return [basic,np.column_stack([basic,anth]),np.column_stack([basic,full])]


def inputs(t,cal,ref):
    ix=t.index
    z=cal["fatmass"].loc[ix]
    cov=terms(t,z,ref)
    values=np.vstack([np.column_stack([cal[k].loc[ix,day].to_numpy(float) for k in MEASURES])
                      for day in ["later"]+([ref] if ref else [])])
    v,error=components(values)
    y=v[:len(t)]
    scale=y.std(axis=0,ddof=1)
    out={"common":(cov[0],y),"size":(cov[1],y),"full":(cov[2],y)}
    if ref:
        early=v[len(t):]
        out["earlier"]=cov[2],early
        out["change"]=cov[2],y-early
        out["past_dxa"]=np.column_stack([cov[2],early[:,:2]]),y
    return out,scale,error


def estimate(t,cal,ref):
    g,units=pd.factorize(t[FAM])
    stat=dict(n=len(t),nf=len(units))
    if len(units)<f.MIN:
        return stat
    raw=clipped(t[["fiber","m_fwd"]].to_numpy(float))
    x,m=zscore(raw).T
    unit=float(raw[:,0].std(ddof=1))
    data,scale,error=inputs(t,cal,ref)
    result={}
    for name,(cov,y) in data.items():
        q=orthogonal(cov)
        r=many(q,x,m,(y-y.mean(axis=0))/scale,g)
        effect=r["ab"]*scale
        check(abs(effect[0]-effect[1]-effect[2])<1.e-9,"balance identity")
        stats={}
        for i,k in enumerate(Y):
            v={a:float(r[a][i]) for a in ("b","ab","sab","total","direct","joint")}
            v.update(a=float(r["a"]),natural=float(effect[i]),per5=float(effect[i]*5/unit),
                     ci=[float(v["ab"]+j*1.96*v["sab"]) for j in (-1,1)])
            stats[k]=v
        result[name]=stats
    if ref:
        for k in Y:
            delta=result["full"][k]["ab"]-result["earlier"][k]["ab"]
            check(abs(delta-result["change"][k]["ab"])<1.e-8,"time identity")
    return dict(**stat,models=result,fiber_sd=unit,scale=scale.tolist(),median_absolute_pp=error)


def analyze(d,cal):
    pages={"future":{},"stool":{},"diary":{}}
    sub=members(d)
    for name in pages:
        ref="" if name=="future" else name
        ok=support(d,cal,ref)
        for label,mask in sub.items():
            pages[name][label]=estimate(d.loc[ok&mask],cal,ref)
    # Only the pooled sample is tested. Subgroup signs describe stability.
    tests=[v for part in pages.values() for row in part["all"].get("models",{}).values()
           for v in row.values()]
    total=len(Y)*(3+6+6)
    for v,q in zip(tests,adjusted([k["joint"] for k in tests],size=total),strict=True):
        v["holm"]=float(q)
    return pages,total


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=anchor.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(anchor.__file__)),"anchor version")
    d,cal,*_=f.input_data()
    pages,size=analyze(d,cal)
    print("PARTITION",size,Y)
    for name,group in pages.items():
        r=group["all"]
        print("SAMPLES",name,[k["n"] for k in group.values()],r.get("fiber_sd"),r.get("median_absolute_pp"))
        for model,row in r.get("models",{}).items():
            print(name,model," ".join("%+.4f/%.4g"%(row[k]["ab"],row[k]["holm"]) for k in Y),
                  "pp/5 %.3f"%row["pctfat"]["per5"])
        for label,info in group.items():
            if "models" in info:
                print("SIGNS",name,label,*(round(v["log_ratio"]["ab"],4) for v in info["models"].values()))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),panels=pages,planned=size))
    print("PARTITION VERIFIED",sha(dest))


if __name__=="__main__":
    main()
