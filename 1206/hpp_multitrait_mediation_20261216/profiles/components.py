"""Separate the dietary components with a common gut score and frozen endpoints.

Within each UPF coding, keep all microbial and phenotype weights fixed.
Fit UPF and lower fibre density simultaneously, each per evaluation SD.
An exact rotation check uses the sum of the two standardized components.
This differs slightly from clipping the composite after summing, so replay
the earlier composite separately. Family uncertainty is conditional on
training and clipping limits. These exploratory estimates are associations.
    python -B profiles/components.py
"""
import os
from pathlib import Path
import sweep as s
import contrast_boot as cb
import contrast_time as ct
import paired_history as ph
import attenuation as a
import numpy as np
import pandas as pd
from inventory import WORK,PID,FAM,KEY,check,sha,write,date,read,raw
from paths import adjusted,grouped,zscore,clipped,orthogonal,many
from phenotypes import distinct,read_clinical

OUT=WORK/"components"
COMPONENTS=("processing","low_fibre")
SAMPLES=("full","history")
SEED=673021


def components(c,diets,m,y,g):
    """Each coefficient holds the other component fixed. Both share one b."""
    check(diets.shape==(len(g),2) and np.isfinite(diets).all(),"two intakes")
    m,y=zscore(m),zscore(y)
    u,v=zscore(clipped(diets)).T
    fits=[]
    for x,other in ((u,v),(v,u)):
        q=orthogonal(np.column_stack([c,other]))
        z=many(q,x,m,y,g)
        pt,inf=a.associations(q,np.column_stack([x,m,y]))
        check(np.allclose(pt[2],z["ab"]),"independent product")
        inf[0]*=np.sqrt((len(g)-1)/(len(g)-q.shape[1]-1))
        inf[1:]*=np.sqrt((len(g)-1)/(len(g)-q.shape[1]-2))
        fits.append((z,inf))
    (p,f),(r,h)=fits
    check(np.allclose(p["b"],r["b"],atol=1.e-10),"common b")
    joint=u+v
    sd=joint.std(ddof=1)
    z=many(orthogonal(np.column_stack([c,u-v])),joint/sd,m,y,g)
    check(np.allclose(z["ab"],(p["ab"]+r["ab"])*sd/2,atol=1.e-10),"change of basis")
    check(np.allclose(z["a"],(p["a"]+r["a"])*sd/2,atol=1.e-10),"first links")
    out={}
    for i,tag in enumerate(ph.TARGETS):
        for name,fit in zip(COMPONENTS,(p,r),strict=True):
            out[tag+"/"+name]=dict(a=float(fit["a"]),b=float(fit["b"][i]),
                ab=float(fit["ab"][i]),p=float(fit["joint"][i]),first_p=float(fit["pa"]))
    measures=np.r_[p["a"]-r["a"],p["ab"]-r["ab"]]
    deriv=np.column_stack([f[0,:,0]-h[0,:,0],f[2]-h[2]])
    return out,measures,deriv,dict(standardized_sum=z["ab"].tolist(),sum_sd=float(sd),
                                   correlation=float(u@v/(len(g)-1)))


def analyze(d,scores,hist,role,ref,seed,reps=19999):
    check(d.index.equals(hist.index) and d.index.is_unique and role in s.EVAL,"alignment")
    values,hold,test=scores
    ok=d.role.eq(role).to_numpy()&test
    universe=pd.Index(d.loc[ok,FAM].unique())
    details,paths,diffs,columns={},{},{},[]
    for support in SAMPLES:
        sel=ok if support=="full" else ok&hist.notna().all(1).to_numpy()
        t=d.loc[sel]
        g,ids=pd.factorize(t[FAM])
        pos=universe.get_indexer(ids)
        check(len(ids)>=s.MIN_FAMILIES and pos.min()>=0,"matched families")
        base=hold[sel]
        names=[k for k in s.BODY+s.NUTRIENTS if k not in ("upf","fiber")]
        z=clipped(t[names].to_numpy(float))
        rich=np.column_stack([base,(z-z.mean(0))/np.maximum(z.std(0),1.e-8),
                              t[s.BEHAV+s.MED].to_numpy(float)])
        if support=="full":
            models={"basic":base,"extended":rich}
        else:
            prior=zscore(clipped(hist.loc[sel,["tg","glu"]].to_numpy(float)))
            models=dict(basic=base,prior=np.column_stack([base,prior]),extended=rich,
                        extended_prior=np.column_stack([rich,prior]))
        for key,(axes,outcomes) in values.items():
            diets=t[[key,"fiber"]].to_numpy(float)*[1.,-1.]
            x,plus,m=zscore(clipped(axes[sel])).T
            y=zscore(clipped(outcomes[sel]))
            for model,c in models.items():
                label="/".join((support,key,model))
                p,pt,inf,diag=components(c,diets,m,y,g)
                anchor=many(orthogonal(np.column_stack([c,plus])),x,m,y,g)["ab"]
                if ref is not None:
                    orig=ref[support]["results"][role]
                    check(len(t)==orig["n"],"same people")
                    k=key+"/"+model
                    expected=(orig["rows"][k+"/matched"]["ab"] if support=="full" else
                              [orig["paths"][k+"/"+tag]["ab"] for tag in ph.TARGETS])
                    check(np.allclose(anchor,expected,atol=1.e-8,rtol=1.e-8),"original projection")
                details[label]=dict(n=len(t),families=len(ids),original=anchor.tolist(),**diag)
                for key2,entry in p.items():
                    paths[label+"/"+key2]=entry
                for tag,v in zip(("first",*ph.TARGETS),pt,strict=True):
                    diffs[label+"/"+tag]=dict(value=float(v))
                u=np.zeros((len(universe),3))
                u[pos]=grouped(inf,g,len(ids))*np.sqrt(len(ids)/(len(ids)-1))
                columns.append(u)
    sd,critical=a.intervals(np.column_stack(columns),seed,reps=reps,quantile=.975)
    for z,se in zip(diffs.values(),sd,strict=True):
        z["interval"]=[float(z["value"]+k*se) for k in (-critical,critical)]
    return dict(details=details,paths=paths,differences=diffs,critical=critical)


def combine(data):
    left,right=[data[k]["paths"] for k in s.EVAL]
    check(len(left)==48 and set(left)==set(right),"test family")
    out={}
    for k,r in left.items():
        v=right[k]
        agree=r["a"]*v["a"]>0 and r["b"]*v["b"]>0
        out[k]=dict(p=max(r["p"],v["p"]) if agree else 1.,ab=[r["ab"],v["ab"]])
    for u,h in zip(out.values(),adjusted([r["p"] for r in out.values()]),strict=True):
        u["holm"]=float(h)
    return out


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=ph.OUT/"estimates.json"
    full=cb.c.OUT/"estimates.json"
    ref=dict(full=s.get(full),history=s.get(parent))
    check(ref["full"]["code"]==sha(Path(cb.c.__file__)) and
          ref["history"]["code"]==sha(Path(ph.__file__)) and
          s.check_dirs()==s.get(s.SAVETO/"checks.json")["code"],"source versions")
    data=s.joined()
    d=data.loc[data.role.isin(s.EVAL)]
    scores=ct.projections(cb.prepare(),d)
    serum=read(raw("lipid"),KEY+["collection_date"],d)
    b=serum.loc[serum.cohort.eq("10k")&serum.research_stage.eq("00_00_visit")]
    day=date(b.set_index(PID,verify_integrity=True).collection_date).reindex(d.index)
    v,_=read_clinical(d,"blood")
    daily=distinct(v.dropna(subset=["date"]),[PID,"date"],["tg","glu"]).reset_index()
    hist=ph.history(d,day,daily)
    results={}
    for i,role in enumerate(s.EVAL):
        r=results[role]=analyze(d,scores,hist,role,ref,SEED+i)
        delta=max(max(abs(np.subtract(k["standardized_sum"],k["original"]))) for k in r["details"].values())
        print("REPLAYED",role,len(r["details"]),"max scaling difference",delta)
        for name,t in r["differences"].items():
            if name.endswith("/lipid") or np.prod(t["interval"])>0:
                print(role,name,"processing-minus-low-fibre %+.5f [%+.5f,%+.5f]"%
                      (t["value"],*t["interval"]))
    pairs=combine(results)
    for k,z in pairs.items():
        print("%-56s %+.5f %+.5f H%.6g"%(k,*z["ab"],z["holm"]))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),full=sha(full),
                    results=results,pairs=pairs,seed=SEED))
    print("COMPONENTS VERIFIED",sha(dest))


if __name__=="__main__":
    main()
