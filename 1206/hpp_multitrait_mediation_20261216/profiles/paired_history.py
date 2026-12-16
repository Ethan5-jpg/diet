"""History adjustment for the matched lipid and CGM comparison.

Use same-day TG and glucose preceding the diary AND both outcome records.
On the same matched participants, evaluate historical labs as outcomes,
then add both to the paired fits. Estimate paired attenuation with the
training fits held fixed. All index outcomes used here predate stool.
    python -B profiles/paired_history.py
"""
from pathlib import Path
import os
import sweep as s
import contrast_time as ct
import contrast_boot as cb
import attenuation as a
import numpy as np
import pandas as pd
from inventory import WORK,PID,FAM,KEY,check,sha,write,date,read,raw
from phenotypes import distinct,read_clinical
from scores import confounders
from paths import adjusted,grouped,zscore,clipped,orthogonal,many
from panel_ranks.ranks import gap_bounds

OUT=WORK/"paired_history"
MODELS=("basic","prior","extended","extended_prior")
TARGETS=("lipid","cgm")
SEED=628193


def history(d,day,daily):
    check(not daily.duplicated([PID,"date"]).any(),"nonunique lab day")
    ok=ct.calendar(d,day).prior_both
    first=pd.concat([d["first"],day,d.startCGM],axis=1).min(1,skipna=False).where(ok)
    lag=(daily[PID].map(first)-daily.date).dt.days
    take=lag.between(1,730)&daily[["tg","glu"]].gt(0).all(1)&np.isfinite(daily[["tg","glu"]]).all(1)
    frame=daily.loc[take,[PID,"tg","glu"]].copy()
    frame[["tg","glu"]]=np.log(frame[["tg","glu"]])
    by=frame.assign(lag=lag.loc[take]).groupby(PID,observed=True)
    z=by[["tg","glu"]].mean()
    z["lag"]=by.lag.min()
    z["visits"]=by.size()
    check(ok.reindex(z.index).all() and z.lag.between(1,730).all(),"prior records")
    return z.reindex(d.index)


def terms(c,x,m,y,g):
    q=orthogonal(c)
    z=many(q,x,m,y,g)
    estimate,der=a.associations(q,np.column_stack([x,m,y]))
    check(np.allclose(estimate[2],z["ab"],atol=1.e-9),"paired product")
    scale=np.sqrt((len(g)-1)/(len(g)-q.shape[1]-2))
    out=[dict(a=float(z["a"]),b=float(z["b"][j]),ab=float(z["ab"][j]),p=float(z["joint"][j]))
         for j in range(y.shape[1])]
    return out,der[2]*scale


def analyze(d,scores,hist,role,seed,reps=19999):
    check(d.index.equals(hist.index) and d.index.is_unique,"history alignment")
    values,hold,test=scores
    use=test&d.role.eq(role).to_numpy()&hist.notna().all(1).to_numpy()
    t=d.loc[use]
    g,ids=pd.factorize(t[FAM])
    check(len(ids)>=s.MIN_FAMILIES and role in s.EVAL,"paired support")
    earlier=hist.loc[use]
    past=zscore(clipped(earlier[["tg","glu"]].to_numpy(float)))
    base=confounders(t,np.ones(len(t),bool))
    names=[u for u in s.BODY+s.NUTRIENTS if u not in ("upf","fiber")]
    w=clipped(t[names].to_numpy(float))
    rich=np.column_stack([hold[use],(w-w.mean(0))/np.maximum(w.std(0),1.e-8),
                         t[s.BEHAV+s.MED].to_numpy(float)])
    paths,checks={},{}
    deriv=[]
    def add(k,pt,u):
        checks[k]=dict(value=float(pt))
        deriv.append(u)
    for label,(axes,outcomes) in values.items():
        x,plus,m=zscore(clipped(axes[use])).T
        y=zscore(clipped(outcomes[use]))
        def fit(c,obs):
            return terms(np.column_stack([c,plus]),x,m,obs,g)
        prev,_=fit(base,past)
        for k,v in zip(ct.ANALYTES,prev,strict=True):
            paths[label+"/past/"+k]=v
        fitted=[]
        for name,c in zip(MODELS,(hold[use],np.column_stack([hold[use],past]),
                                   rich,np.column_stack([rich,past])),strict=True):
            rows,u=fit(c,y)
            key=label+"/"+name
            for tag,r0 in zip(TARGETS,rows,strict=True):
                paths[key+"/"+tag]=r0
            pt=np.array([z["ab"] for z in rows])
            fitted.append((pt,u))
            for j,tag in enumerate(TARGETS):
                add(key+"/"+tag,pt[j],u[:,j])
            add(key+"/minus",pt[0]-pt[1],u[:,0]-u[:,1])
            add(key+"/plus",pt[0]+pt[1],u[:,0]+u[:,1])
        for i in (0,2):
            delta=fitted[i][0]-fitted[i+1][0]
            mat=fitted[i][1]-fitted[i+1][1]
            for j,tag in enumerate(TARGETS):
                add(label+"/"+MODELS[i]+"/change_"+tag,delta[j],mat[:,j])
    # 97.5% per-panel simultaneous ranges, accounting for the two panels.
    u=grouped(np.column_stack(deriv),g,len(ids))*np.sqrt(len(ids)/(len(ids)-1))
    sd,crit=a.intervals(u,seed,reps=reps,quantile=.975)
    for r0,se in zip(checks.values(),sd,strict=True):
        r0["interval"]=[float(r0["value"]+k*se) for k in (-crit,crit)]
    gaps={}
    for label in values:
        for name in MODELS:
            key=label+"/"+name
            x,y=[checks[key+"/"+k]["value"] for k in TARGETS]
            v=gap_bounds(*(checks[key+"/"+k]["interval"] for k in ("minus","plus")))
            check(v[0]<=abs(x)-abs(y)<=v[1],"paired absolute difference")
            gaps[key]=dict(value=abs(x)-abs(y),interval=v)
    return dict(n=len(t),families=len(ids),paths=paths,comparisons=checks,gaps=gaps,critical=crit,
                timing={k:earlier[k].quantile([.1,.5,.9]).tolist() for k in ("lag","visits")})


def replicate(data):
    a0,b0=[data[role]["paths"] for role in s.EVAL]
    check(set(a0)==set(b0) and len(a0)==len(cb.c.BOUNDS)*(2+2*len(MODELS)),"test family")
    out={}
    for k,x in a0.items():
        y=b0[k]
        agree=min(x["a"],y["a"],x["b"],y["b"])>0
        out[k]=dict(p=max(x["p"],y["p"]) if agree else 1.)
    for z,h in zip(out.values(),adjusted([u["p"] for u in out.values()]),strict=True):
        z["holm"]=float(h)
    return out


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=ct.OUT/"estimates.json"
    ref=s.get(parent)
    check(ref["code"]==sha(Path(ct.__file__)) and ref["bootstrap_source"]==sha(Path(cb.__file__))
          and s.check_dirs()==s.get(s.SAVETO/"checks.json")["code"],"versions")
    data=s.joined()
    d=data.loc[data.role.isin(s.EVAL)]
    inputs=ct.projections(cb.prepare(),d)
    serum=read(raw("lipid"),KEY+["collection_date"],d)
    b=serum.loc[serum.cohort.eq("10k")&serum.research_stage.eq("00_00_visit")]
    day=date(b.set_index(PID,verify_integrity=True).collection_date).reindex(d.index)
    anchor=ct.timed(d,day,inputs,s.get(cb.c.OUT/"estimates.json")["results"])
    check(anchor["results"]==ref["matched"]["results"],"timing replay")
    v,_=read_clinical(d,"blood")
    daily=distinct(v.dropna(subset=["date"]),[PID,"date"],["tg","glu"]).reset_index()
    hist=history(d,day,daily)
    results={}
    for i,role in enumerate(s.EVAL):
        z=results[role]=analyze(d,inputs,hist,role,SEED+i)
        print("HISTORY",role,z["n"],z["families"],z["timing"],z["critical"])
        for k,t in z["comparisons"].items():
            if "/change_" in k:
                print(k,"%+.5f [%+.5f,%+.5f]"%(t["value"],*t["interval"]))
    both=replicate(results)
    for k,t in both.items():
        v=[results[r]["paths"][k]["ab"] for r in s.EVAL]
        print("%-34s %+.5f %+.5f H%.6g"%(k,*v,t["holm"]))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),adjustment=sha(Path(a.__file__)),
                    results=results,replication=both,seed=SEED))
    print("PAIRED HISTORY VERIFIED",sha(dest))


if __name__=="__main__":
    main()
