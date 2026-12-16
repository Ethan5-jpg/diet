"""Earlier routine triglycerides as a negative-time outcome and a covariate.

Remove all known families with post-stool routine TG from the principal comparison.
The same two internal panels contributed to earlier exploration, so interpret as
a sensitivity analysis even with this further split.
    python -B profiles/history.py
"""
from pathlib import Path
import os
import sweep as s
import attenuation as a
import lipid_sets as lip
import numpy as np
import pandas as pd
from inventory import WORK, KEY, PID, FAM, check, write, sha, raw, read, date
from paths import clipped, zscore, many, orthogonal, grouped, adjusted
from scores import confounders
from labs import aggregate
from phenotypes import distinct, read_clinical

OUT=WORK/"earlier_tg"
TARGETS=("profile","TAG")
LAYERS=("basic","past","body","nutrients","both","all","ext","ext_past")
METHODS=("ordinary","constrained")
CONTRASTS=("basic","past","removed","ext","ext_past","body_part","nutrition_part","history_part",
           "nutrition_less_body","nutrition_less_history")


def history(d,daily,assay):
    check(d.index.equals(assay.index),"assay order")
    # Require the entire pre-window to precede the earlier of diary and serum assay.
    timing=d.copy()
    timing["first"]=pd.concat([d["first"],assay],axis=1).min(axis=1)
    t=aggregate(timing,daily,"tg")
    eligible=(assay.notna()&d["last"].lt(d.gut_date)&assay.lt(d.gut_date)&t.pre.notna())
    first=timing["first"]
    extra=t.loc[eligible].copy()
    extra["lag"]=(first-extra.pre_day).dt.days
    check(extra.lag.between(1,730).all() and extra.pre_day.lt(assay.loc[eligible]).all()
          and extra.pre_day.lt(d.loc[eligible,"first"]).all(),"prior must precede both")
    # Exclude families using the full evaluation set, not just the serum subset.
    excluded=set(d.loc[t.post.notna()|d.late_tg.gt(0),FAM])
    extra["independent"]=~d.loc[extra.index,FAM].isin(excluded)
    check(not set(d.loc[extra.index[extra.independent],FAM])&excluded,"overlap")
    return extra


def factorial(c,t,x,z,y,g,past):
    """All eight combinations of three blocks and paired fully expanded fits."""
    body,nut,logging,beh,med=a.build_blocks(t)
    hist=past[:,None]
    blocks=[body,nut,hist]
    p,u,scores=[],[],[]
    for mask in (0,4,1,2,3,7,11,15,5,6):
        cols=[c]+[k for j,k in enumerate(blocks) if mask&(1<<j)]
        if mask&8:
            cols.extend([logging,beh,med])
        q=orthogonal(np.column_stack(cols))
        v=np.column_stack([x,z,y])
        pt,der=a.associations(q,v)
        ref=many(q,x,z,y,g)
        check(np.allclose(pt[2],ref["ab"],atol=1.e-9),"product")
        p.append(pt[2])
        u.append(der[2])
        scores.append([dict(a=float(ref["a"]),b=float(b),ab=float(r),p=float(pval))
                       for r,b,pval in zip(ref["ab"],ref["b"],ref["joint"],strict=True)])
    def contrasts(values):
        # Binary masks in increasing numerical order, excluding expanded models.
        vals=np.stack(values)
        h=a.marginal(vals[[0,2,3,4,1,8,9,5]],3)
        return np.stack([vals[0],vals[1],vals[0]-vals[1],vals[6],vals[7],
                         h[0],h[1],h[2],h[1]-h[0],h[1]-h[2]])
    return contrasts(p),contrasts(u),scores[:len(LAYERS)]


def analyze(d,values,frac,seed):
    g,groups=pd.factorize(d[FAM])
    check(len(groups)>=100 and d.role.nunique()==1 and d.role.iloc[0] in s.EVAL,"support")
    x=zscore(clipped(d.upf.to_numpy(float)))
    y=zscore(clipped(values))
    past=zscore(clipped(d.pre.to_numpy(float)))
    c0=confounders(d,np.ones(len(d),bool))
    c=np.column_stack([c0,frac])
    entry={}
    deriv,paths=[],[]
    for name in METHODS:
        z=zscore(clipped(d["upf_"+name].to_numpy(float)))
        # No serum coverage covariates for a prior outcome.
        r=many(orthogonal(c0),x,z,past,g)
        old=dict(a=float(r["a"]),b=float(r["b"][0]),ab=float(r["ab"][0]),p=float(r["joint"][0]))
        paths.append(old)
        p,u,grid=factorial(c,d,x,z,y,g,past)
        rows={}
        for j,key in enumerate(TARGETS):
            curve=dict(zip(LAYERS,[b[j] for b in grid],strict=True))
            paths.extend(curve.values())
            dif={}
            for i,k in enumerate(CONTRASTS):
                dif[k]=dict(value=float(p[i,j]))
                deriv.append(u[i,:,j])
            rows[key]=dict(curve=curve,comparison=dif)
        entry[name]=dict(prior=old,targets=rows)
    mat=grouped(np.column_stack(deriv),g,len(groups))*np.sqrt(len(groups)/(len(groups)-1))
    sd,crit=a.intervals(mat,seed)
    stats=[v for r in entry.values() for out in r["targets"].values() for v in out["comparison"].values()]
    for q,se in zip(stats,sd,strict=True):
        q["bounds"]=[float(q["value"]+i*crit*se) for i in (-1,1)]
    # Bonferroni over the two panels after Holm over the within-panel paths.
    for v,h in zip(paths,adjusted([p["p"] for p in paths]),strict=True):
        v["holm"]=float(min(1.,2*h))
    return dict(n=len(d),families=len(groups),paths=len(paths),tests=len(stats),critical=crit,
                count=d.pre_count.quantile([.1,.5,.9]).tolist(),lag=d.lag.quantile([.1,.5,.9]).tolist(),
                estimates=entry)


def display(role,r):
    print("SET",role,r["n"],r["families"],r["lag"],r["tests"],r["paths"])
    for method,v in r["estimates"].items():
        p=v["prior"]
        print(role,method,"PRIOR %+.5f H%.4g"%(p["ab"],p["holm"]))
        for key,target in v["targets"].items():
            print(key," ".join("%+.4f"%w["ab"] for w in target["curve"].values()))
            z=target["comparison"]
            for label in ("past","removed","nutrition_less_body","nutrition_less_history"):
                print("%-23s %+.5f [%+.5f,%+.5f]"%(label,z[label]["value"],*z[label]["bounds"]))


def run():
    tr,y,d,yy=lip.data_load()
    b=s.learn(tr,y,["lipid"])["lipid","upf"]
    v,f=s.score_profile(yy,b)
    keys=lip.sets(y)["mean_tag"]
    z,tf=lip.ranked_groups(y,yy,{"tag":keys})["tag"]
    assays=read(raw("lipid"),KEY+["collection_date"],d)
    assays=assays.loc[assays.cohort.eq("10k")&assays.research_stage.eq("00_00_visit")]
    a0=date(assays.set_index(PID,verify_integrity=True).collection_date).reindex(d.index)
    src,_=read_clinical(d,"blood")
    daily=distinct(src.dropna(subset=["date"]),[PID,"date"],["tg"]).reset_index()
    hist=history(d,daily,a0)
    t=d.join(hist)
    ok=s.common_rows(t)&np.isfinite(v)&np.isfinite(z)&t.pre.notna().to_numpy()
    out={}
    for j,role in enumerate(s.EVAL):
        mask=ok&t.role.eq(role).to_numpy()&t.independent.eq(True).to_numpy()
        r=analyze(t.loc[mask],np.column_stack([v,z])[mask],np.column_stack([f,tf])[mask],121770+j)
        display(role,r)
        r["eligible"]=int((ok&t.role.eq(role).to_numpy()).sum())
        out[role]=r
    return out


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=s.check_dirs()
    results=run()
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),sweep=parent,results=results))
    print("HISTORY VERIFIED",sha(dest))


if __name__=="__main__":
    main()
