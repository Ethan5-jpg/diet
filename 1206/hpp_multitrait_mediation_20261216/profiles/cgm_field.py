"""Pair total DXA fat mass with the entire retained CGM field.

Test each available metric on its own overlap with DXA. Choose the strongest
non-mean CGM comparator using discovery only. Also evaluate a discovery-trained
multivariate CGM outcome. Hold scores and clipping limits fixed in inference.
Internal evaluation sets have already been used for exploration.
    python -B profiles/cgm_field.py
"""
import os
from pathlib import Path
import sweep as s
import attenuation as a
from inventory import WORK,FAM,check,sha,write
from paths import clipped,grouped,orthogonal,zscore,many
from scores import confounders
from panel_ranks.ranks import gap_bounds
import numpy as np
import pandas as pd

OUT=WORK/"cgm_field"
DIETS=("fiber","upf")
LABEL="trained_CGM"
MEAN="meanCGM"


def paired(t,x,y,coverage=None,minimum=100,discovery=False):
    """Estimate the two standardized products on identical people, devices and controls."""
    keep=t[[x,"gut_"+x,"fatmass","device"]].notna().all(1).to_numpy()&np.isfinite(y)
    d=t.loc[keep]
    g,units=pd.factorize(d[FAM])
    target=y[keep]
    if len(units)<minimum or len(np.unique(target))<10 or np.std(clipped(target))<1.e-10:
        return None
    c=confounders(d,np.ones(len(d),bool),True)
    if discovery:
        c=np.column_stack([c,d[s.FOLD].to_numpy(float)])
    if coverage is not None:
        c=np.column_stack([c,coverage[keep]])
    q=orthogonal(c)
    values=np.column_stack([d[x],d["gut_"+x],d.fatmass,target])
    v=zscore(clipped(values))
    r=many(q,v[:,0],v[:,1],v[:,2:],g)
    p,u=a.associations(q,v)
    check(np.allclose(p[2],r["ab"],atol=1.e-10),"product mismatch")
    z=p[2]
    mat=grouped(u[2],g,len(units))*np.sqrt(len(units)/(len(units)-1)*(len(d)-1)/(len(d)-q.shape[1]-2))
    info=dict(n=len(d),families=len(units),a=float(p[0,0]),b=p[1].tolist(),
              ab=z.tolist(),gap=float(abs(z[0])-abs(z[1])),
              signed=[float(z[0]-z[1]),float(z[0]+z[1])])
    return info,units,np.column_stack([mat[:,0]-mat[:,1],mat[:,0]+mat[:,1]])


def nominate(d,y,x):
    check(d.role.eq("discovery").all() and d.index.equals(y.index),"discovery only")
    est={}
    for k in y:
        if k==MEAN:
            continue
        value=paired(d,x,y[k].to_numpy(float),minimum=200,discovery=True)
        if value is not None:
            est[k]=value[0]
    check(len(est)>0,"no comparator")
    key=min(est,key=lambda k:(-abs(est[k]["ab"][1]),k))
    return dict(target=key,all=est)


def total_intervals(rows,mat,label,seed,draws):
    """Guard magnitudes using simultaneous sums and differences, including near zero."""
    se,crit=a.intervals(mat,seed,reps=draws,quantile=.975)
    for i,r in enumerate(rows):
        z=np.array(r["signed"])[:,None]+crit*se[2*i:2*i+2,None]*[-1.,1.]
        low,high=gap_bounds(*z)
        check(low<=r["gap"]<=high,"paired bounds")
        r[label]=dict(signed=z.tolist(),magnitude=[low,high])
    return crit


def evaluate(d,y,names,spec,seed,draws=19999):
    check(d.index.equals(y.index) and d.role.nunique()==1 and d.role.iloc[0] in s.EVAL,"evaluation set")
    ids=pd.Index(d[FAM].unique())
    rows,der,focus=[],[],[]
    for x in DIETS:
        selected=names[x]["target"]
        score,f=s.score_profile(y,spec["cgm",x])
        for name in [*y.columns,LABEL]:
            if name==LABEL:
                fit=paired(d,x,score,f)
            else:
                fit=paired(d,x,y[name].to_numpy(float))
            if fit is None:
                continue
            record,units,local=fit
            record.update(diet=x,key=name)
            align=ids.get_indexer(units)
            check(align.min()>=0,"family alignment")
            u=np.zeros((len(ids),2))
            u[align]=local
            if name in (MEAN,selected,LABEL):
                focus.append(len(rows))
            der.append(u)
            rows.append(record)
    allcrit=total_intervals(rows,np.column_stack(der),"all",seed,draws)
    corecrit=total_intervals([rows[j] for j in focus],np.column_stack([der[j] for j in focus]),
                             "focused",seed+1,draws)
    return dict(rows=rows,comparisons=len(rows),critical=allcrit,
                focused=len(focus),focused_critical=corecrit)


def shared(results):
    def wins(role,x,sign):
        return {r["key"] for r in results[role]["rows"] if r["diet"]==x
                and min(sign*j for j in r["all"]["magnitude"])>0}
    output={}
    for x in DIETS:
        stats={}
        for name,m in [("fat",1),("cgm",-1)]:
            stats[name]=sorted(set.intersection(*(wins(role,x,m) for role in s.EVAL)))
        output[x]=stats
    return output


def display(results,names):
    for role,v in results.items():
        print(role,"estimable",v["comparisons"],"c",round(v["critical"],4))
        for x in DIETS:
            rows=[w for w in v["rows"] if w["diet"]==x]
            best=max(rows,key=lambda w:abs(w["ab"][1]))
            print(x,"largest observed",best["key"],round(best["ab"][1],5),
                  "wins",sum(w["all"]["magnitude"][0]>0 for w in rows),"of",len(rows))
            for w in rows:
                if "focused" in w:
                    print("%-26s %d fat%+.5f cgm%+.5f gap%+.5f 6[%+.5f,%+.5f] all[%+.5f,%+.5f]"%
                          (w["key"],w["n"],*w["ab"],w["gap"],*w["focused"]["magnitude"],*w["all"]["magnitude"]))
    print("SHARED",[(x,len(v["fat"]),len(v["cgm"])) for x,v in shared(results).items()])


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    ver=s.check_dirs()
    data=s.joined()
    check(data.groupby(FAM).role.nunique().max()==1,"overlapping families")
    tr=data.loc[data.role.eq("discovery")]
    raw=s.training_panel(tr)
    cols=[k for k in raw if s.group(k)=="cgm"]
    y=raw[cols]
    weights=s.learn(tr,y,["cgm"])
    names={x:nominate(tr,y,x) for x in DIETS}
    print("DISCOVERY",len(cols),[(x,v["target"],len(weights["cgm",x][0])) for x,v in names.items()])
    results={}
    for i,role in enumerate(s.EVAL):
        d=data.loc[data.role.eq(role)]
        yy=s.assemble(d,cols)[cols]
        results[role]=r=evaluate(d,yy,names,weights,16580+11*i)
        mean=next(z for z in r["rows"] if z["diet"]=="fiber" and z["key"]==MEAN)
        expected=s.get(WORK/role/"replication.json")["pairs"]["fatmass"]
        check(mean["n"]==expected["n"] and abs(mean["gap"]-expected["gap"])<1.e-8,"original mean replay")
    display(results,names)
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),sweep=ver,weights=s.fingerprint(weights),selection=names,
                    fields=cols,results=results,shared=shared(results)))
    print("CGM FIELD VERIFIED",sha(dest))


if __name__=="__main__":
    main()
