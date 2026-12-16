"""Check if the UPF result depends on mean-related features or learned weights.

Remove device-specific glucose level trends in discovery. Apply the fixed
transform to two test groups before regression. Use disjoint feature sets and
equal weights alongside the full learned outcome. Same-sample decompositions
are conditional on the learned projections and do not identify causal pathways.
    python -B profiles/variability.py
"""
from pathlib import Path
import os
import glucose as g
import sweep as s
import attenuation as a
from inventory import WORK,FAM,check,sha,write
from paths import many,zscore,clipped,orthogonal,adjusted,grouped
from scores import confounders
import numpy as np
import pandas as pd

OUT=WORK/"variability"
KEYS=["daySD","betweenSD","cgm:cgm_mag","cgm:cgm_mage","cgm:cgm_modd","cgm:cgm_conga"]
Y=("mean","full48","equal_raw","equal_resid","half1","half2","omit_MAG","ridge6")
MODELS=("all_people","same_people","expanded")
DIFF=("change","via_a","via_b","body","nutrition","other","nutrition_vs_body")


def design(level,devices,levels):
    """Per-device cubic function. No mean relationship estimated from test outcomes."""
    check(set(devices)<=set(levels),"new sensor")
    return np.column_stack([(devices==k)*(level**j) for k in levels for j in range(4)])


def projections(tr,t,old):
    check(tr.role.eq("discovery").all() and t.role.isin(s.EVAL).all()
          and not set(tr[FAM])&set(t[FAM]),"training split")
    get=lambda d:d[["meanCGM",*KEYS]].to_numpy(float)
    training=get(tr)
    lo,hi=np.quantile(training,[.01,.99],axis=0)
    v=np.clip(training,lo,hi)
    mu,sd=v.mean(0),v.std(0)
    check(np.isfinite(sd).all() and sd.min()>1.e-9,"features")
    levels=sorted(tr.device.unique())
    def build(d):
        z=(np.clip(get(d),lo,hi)-mu)/sd
        return design(z[:,0],d.device.to_numpy(),levels),z[:,1:]
    c,m=build(tr)
    ce,me=build(t)
    fit=np.linalg.lstsq(c,m,rcond=1.e-10)[0]
    delta=m-c@fit
    spread=delta.std(0)
    check(spread.min()>1.e-8 and np.max(abs(c.T@delta))/len(c)<1.e-8,"residualization")
    u=(me-ce@fit)/spread
    vx,vm=zscore(clipped(tr[["upf","gut_upf"]].to_numpy(float))).T
    mix=np.column_stack([confounders(tr,np.ones(len(tr),bool),True),c,tr[s.FOLD].to_numpy(float),vx])
    w=s.ridge_direction(delta/spread,vm,mix)
    output=np.column_stack([t.meanCGM,old,me.mean(1),u.mean(1),u[:,:3].mean(1),
                            u[:,3:].mean(1),np.delete(u,2,axis=1).mean(1),u@w])
    check(np.allclose(output[:,3],output[:,4:6].mean(1)) and np.isfinite(output).all(),"equal weights")
    return output


def fit(t,data):
    c=confounders(t,np.ones(len(t),bool),True)
    v=zscore(clipped(np.column_stack([t.upf,t.gut_upf,data])))
    grp,levels=pd.factorize(t[FAM])
    check(len(levels)>=100,"few families")
    r=many(orthogonal(c),v[:,0],v[:,1],v[:,2:],grp)
    return c,v,grp,len(levels),r


def entries(stats):
    return {k:dict(a=float(stats["a"]),b=float(b),ab=float(p),joint=float(w))
            for k,b,p,w in zip(Y,stats["b"],stats["ab"],stats["joint"],strict=True)}


def analyse(t,data,seed,reps=19999):
    c,v,grp,nf,z=fit(t,data)
    raw=entries(z)
    use=np.isfinite(t[s.COV].to_numpy(float)).all(1)
    d=t.loc[use]
    c,v,grp,nf0,z=fit(d,data[use])
    basic=entries(z)
    blocks=a.build_blocks(d)
    full=entries(many(orthogonal(np.column_stack([c,*blocks])),v[:,0],v[:,1],v[:,2:],grp))
    point,inf,cube=a.factorial(c,blocks,v,grp)
    check(np.allclose(cube[-1,2],[full[k]["ab"] for k in Y]),"expanded paths")
    def select(v):
        return np.stack([v[2],v[3],v[4],v[5],v[6],v[7:].sum(0),v[6]-v[5]])
    p=select(point)
    h=select(inf.reshape(len(d),len(a.ROWS),len(Y)).transpose(1,0,2))
    mat=h.transpose(1,0,2).reshape(len(d),-1)
    gu=grouped(mat,grp,nf0)*np.sqrt(nf0/(nf0-1))
    sig,crit=a.intervals(gu,seed,reps=reps)
    intervals=p[...,None]+crit*sig.reshape(*p.shape,1)*[-1,1]
    comp={}
    for i,k in enumerate(Y):
        comp[k]={label:dict(value=float(p[j,i]),bounds=intervals[j,i].tolist()) for j,label in enumerate(DIFF)}
    return dict(n=len(t),families=nf,complete=len(d),full_families=nf0,
                models=dict(zip(MODELS,[raw,basic,full],strict=True)),contrasts=comp,
                tests=len(sig),critical=crit,correlation=np.corrcoef(data.T).tolist())


def combine(results):
    pairs={}
    for model in MODELS:
        for key in Y:
            z=[results[role]["models"][model][key] for role in s.EVAL]
            same=min(r["a"] for r in z)>0 and z[0]["b"]*z[1]["b"]>0
            p=max(r["joint"] for r in z) if same else 1.
            pairs[model+"/"+key]=dict(p=p,ab=[v["ab"] for v in z])
    for u,q in zip(pairs.values(),adjusted([v["p"] for v in pairs.values()]),strict=True):
        u["holm"]=float(q)
    return pairs


def prepare():
    data=s.joined()
    train=data.loc[data.role.eq("discovery")]
    y=s.training_panel(train)
    names=[k for k in y if s.group(k)=="cgm"]
    spec=s.learn(train,y[names],["cgm"])["cgm","upf"]
    hold=data.loc[data.role.isin(s.EVAL)]
    yy=s.assemble(hold,names)[names]
    u,f=s.score_profile(yy,spec)
    def frame(d,z):
        check(d.index.equals(z.index) and np.allclose(d.meanCGM,z.meanCGM,equal_nan=True),"alignment")
        use=d.meanCGM.notna()&d.device.notna()
        out=d.loc[use].copy()
        out[KEYS]=z.loc[use,KEYS]
        check(out[KEYS].notna().all().all() and out[["upf","gut_upf"]].notna().all().all(),"complete CGM")
        return out,use
    tr,_=frame(train,y)
    t,valid=frame(hold,yy)
    check(np.all(f[valid]==1.) and len(spec[0])==len(names),"parent coverage")
    return t,projections(tr,t,u[valid]),len(tr)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    ver=s.check_dirs()
    parent=g.OUT/"estimates.json"
    ref=s.get(parent)
    check(ref["code"]==sha(Path(g.__file__)),"glucose code")
    t,score,n=prepare()
    results={}
    for i,role in enumerate(s.EVAL):
        use=t.role.eq(role).to_numpy()
        u=results[role]=analyse(t.loc[use],score[use],20131+i)
        prev=ref["results"][role]
        check(u["n"]==prev["n"],"same population")
        for model,old in [("all_people","basic"),("expanded","expanded")]:
            check(abs(u["models"][model]["full48"]["ab"]-
                      prev["detail"]["upf/trained_CGM/"+old]["ab"])<1.e-8,"CGM anchor")
        print("SUPPORT",role,n,u["n"],u["complete"],"tests",u["tests"])
        for k in ("full48","equal_resid","omit_MAG","ridge6"):
            print(role,k," ".join("%s%+.5f%s"%(tag,v["value"],"*" if np.prod(v["bounds"])>0 else "")
                                 for tag,v in u["contrasts"][k].items()))
    r=combine(results)
    for k,v in r.items():
        print("%-28s %+.5f %+.5f H%.5g"%(k,*v["ab"],v["holm"]))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),sweep=ver,
                    results=results,comparisons=r,keys=KEYS,training=n))
    print("VARIABILITY VERIFIED",sha(dest))


if __name__=="__main__":
    main()
