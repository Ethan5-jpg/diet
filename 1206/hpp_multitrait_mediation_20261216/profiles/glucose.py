"""Evaluate CGM on all eligible participants, including those without a DXA.

One test family for every retained exposure-CGM pair and two learned scores.
Stress-test the discovery nominees and composites against mean glucose.
The no-DXA analysis excludes families with an earlier paired DXA-CGM estimate.
These are sensitivity analyses on reused evaluation groups.
    python -B profiles/glucose.py
"""
import os
from pathlib import Path
import cgm_field as field
import sweep as s
import attenuation as a
import numpy as np
import pandas as pd
from inventory import FAM,WORK,sha,write,check
from paths import clipped,zscore,many,orthogonal,grouped,adjusted
from scores import confounders
from panel_ranks.ranks import gap_bounds

OUT=WORK/"glucose"
X=field.DIETS
MEAN=field.MEAN
LEARNED=field.LABEL
BASE=("basic","no_dxa","device_quarter","earlier","given_mean","expanded")


def support(t):
    base=t.meanCGM.notna()&t.device.notna()
    seen=t.loc[base&t.fatmass.notna(),FAM].unique()
    return base&~t[FAM].isin(seen)


def summary(t,x,y,extra=None,coverage=None):
    g,u=pd.factorize(t[FAM])
    check(len(u)>=100 and g.min()>=0,"family support")
    q=confounders(t,np.ones(len(t),bool),True)
    if coverage is not None:
        q=np.column_stack([q,coverage])
    if extra is not None:
        q=np.column_stack([q,extra])
    q=orthogonal(q)
    v=zscore(clipped(np.column_stack([t[x],t["gut_"+x],y])))
    ref=many(q,v[:,0],v[:,1],v[:,2:],g)
    check(np.allclose(ref["ab"]+ref["direct"],ref["total"]),"product identity")
    out=[dict(a=float(ref["a"]),b=float(b),ab=float(r),p=float(p),n=len(t),families=len(u))
         for b,r,p in zip(ref["b"],ref["ab"],ref["joint"],strict=True)]
    return out,(q,v,g,u)


def compare(t,x,y,indices,mask,mode,f):
    if mode=="no_dxa":
        mask &= support(t).to_numpy()
    elif mode=="earlier":
        mask &= t.endCGM.lt(t.gut_date).to_numpy()
    elif mode=="expanded":
        mask &= np.isfinite(t[s.COV].to_numpy(float)).all(1)
    elif mode.startswith("device_") and mode!="device_quarter":
        mask &= t.device.eq(mode[7:]).fillna(False).to_numpy(bool)
    d=t.loc[mask]
    if d[FAM].nunique()<100:
        return None
    extra=None
    if mode=="expanded":
        extra=s.extra(d,x)
    elif mode=="device_quarter":
        k=d["first"].dt.to_period("Q").astype(str)+" "+d.device.astype(str)
        extra=pd.get_dummies(k,dtype=float).to_numpy()
    elif mode=="given_mean":
        extra=clipped(d.meanCGM.to_numpy(float))
    values=y[mask] if mode=="given_mean" else np.column_stack([y[mask],d.meanCGM])
    z,(q,v,g,u)=summary(d,x,values,extra,None if f is None else f[mask])
    out=z[0].copy()
    if mode=="given_mean":
        return out,None
    p,r=a.associations(q,v)
    check(np.allclose(p[2],[q["ab"] for q in z],atol=1.e-9),"slopes")
    num=grouped(r[2],g,len(u))*np.sqrt(len(u)/(len(u)-1)*(len(d)-1)/(len(d)-q.shape[1]-2))
    slots=indices.get_indexer(u)
    check(slots.min()>=0,"missing families")
    mat=np.zeros((len(indices),2))
    mat[slots,0]=num[:,0]-num[:,1]
    mat[slots,1]=num[:,0]+num[:,1]
    a0,b0=p[2]
    out.update(mean=z[1],gap=float(abs(a0)-abs(b0)),signed=[float(a0-b0),float(a0+b0)])
    return out,mat


def evaluate(t,y,spec,selected,devices,seed,reps=19999):
    check(t.index.equals(y.index) and t.role.nunique()==1 and t.role.iloc[0] in s.EVAL,"evaluation panel")
    check(np.allclose(t.meanCGM,y[MEAN],equal_nan=True),"mean replay")
    standard=t.device.notna()&t.meanCGM.notna()
    fam=pd.Index(t[FAM].unique())
    modes=(*BASE,*("device_"+k for k in devices))
    allset,detail,table,cols={},{},[],[]
    for x in X:
        score,coverage=s.score_profile(y,spec["cgm",x])
        ok=(standard&t[x].notna()&t["gut_"+x].notna()).to_numpy()
        for k in [*y,LEARNED]:
            code=x+"/"+k
            raw=score if k==LEARNED else y[k].to_numpy(float)
            f=coverage if k==LEARNED else None
            valid=ok&np.isfinite(raw)
            d=t.loc[valid]
            if d[FAM].nunique()<100 or len(np.unique(raw[valid]))<10 or np.std(clipped(raw[valid]))<1.e-10:
                continue
            val,_=summary(d,x,raw[valid],coverage=None if f is None else f[valid])
            allset[code]=val[0]
            if k not in (selected[x],LEARNED):
                continue
            for mode in modes:
                got=compare(t,x,raw,fam,valid.copy(),mode,f)
                if got is None:
                    continue
                row,mat=got
                if mode=="basic":
                    check(abs(row["ab"]-allset[code]["ab"])<1.e-9,"primary slope")
                detail[code+"/"+mode]=row
                if mat is not None:
                    table.append(row)
                    cols.append(mat)
    crit=field.total_intervals(table,np.column_stack(cols),"all",seed,reps)
    for z in table:
        z["vs_mean"]=gap_bounds(*z["all"]["signed"])
    return dict(allset=allset,detail=detail,critical=crit,modes=list(modes),
                n=int(standard.sum()),new=int(support(t).sum()),
                ordered=int((standard&t["last"].lt(t.gut_date)&t.startCGM.gt(t.gut_date)).sum()))


def replication(r,o,size):
    keys=sorted(set(r)&set(o))
    values=[]
    for k in keys:
        same=r[k]["a"]>0 and o[k]["a"]>0 and r[k]["b"]*o[k]["b"]>0
        values.append(max(r[k]["p"],o[k]["p"]) if same else 1.)
    h=adjusted(values,size=size)
    return {k:dict(p=float(v),holm=float(w),ab=[r[k]["ab"],o[k]["ab"]])
            for k,v,w in zip(keys,values,h,strict=True)}


def run():
    source=field.OUT/"estimates.json"
    record=s.get(source)
    check(record["code"]==sha(Path(field.__file__)) and s.check_dirs()==record["sweep"],"parent code")
    data=s.joined()
    check(data.groupby(FAM).role.nunique().max()==1,"overlap")
    tr=data.loc[data.role.eq("discovery")]
    names=record["fields"]
    y=s.training_panel(tr)[names]
    weights=s.learn(tr,y,["cgm"])
    check(s.fingerprint(weights)==record["weights"],"locked scores")
    selected={k:record["selection"][k]["target"] for k in X}
    devices=sorted(data.device.dropna().unique().tolist())
    results={}
    for i,role in enumerate(s.EVAL):
        t=data.loc[data.role.eq(role)]
        obs=s.assemble(t,names)[names]
        z=evaluate(t,obs,weights,selected,devices,441330+i)
        results[role]=z
        print("SET",role,z["n"],"without paired DXA families",z["new"],"ordered",z["ordered"])
    r,o=[results[k] for k in s.EVAL]
    nall=len(X)*(len(y.columns)+1)
    nsub=len(X)*2*len(r["modes"])
    raw=replication(r["allset"],o["allset"],nall)
    sub=replication(r["detail"],o["detail"],nsub)
    print("ALL",len(raw),nall,"PASS",sum(z["holm"]<.05 for z in raw.values()),"DETAIL",nsub)
    for key,v in sorted(raw.items(),key=lambda q:q[1]["p"])[:10]:
        print("%-35s %+.5f %+.5f p%.4g H%.4g"%(key,*v["ab"],v["p"],v["holm"]))
    for key,v in sub.items():
        if key.endswith("/basic") or key.endswith("/no_dxa") or key.endswith("/given_mean") or v["holm"]<.05:
            bounds=[x["detail"][key].get("vs_mean",[]) for x in (r,o)]
            print("%-52s %+.5f %+.5f H%.4g"%(key,*v["ab"],v["holm"]),"bounds",
                  [[round(j,4) for j in vec] for vec in bounds])
    return dict(code=sha(Path(__file__)),parent=sha(source),results=results,allset=raw,
                detail=sub,counts=[nall,nsub],selected=selected)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    results=run()
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,results)
    print("GLUCOSE VERIFIED",sha(dest))


if __name__=="__main__":
    main()
