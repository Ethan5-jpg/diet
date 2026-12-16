"""Test two diet variables and both microbial scores in one linear system.

Express the same models in two bases: UPF and fibre density separately, and
standardized UPF minus/plus standardized fibre. Apply the same transformation
to the respective microbial scores. Compare the total indirect projection
through their joint span. The distribution across individual intermediates
is basis dependent. All outcomes, including nulls, are retained.
    python -B profiles/patterns.py
"""
from pathlib import Path
import os
import sweep as s
import heart as h
import lipid_sets as lip
import attenuation as a
import numpy as np
import pandas as pd
from paths import clipped,zscore,adjusted,grouped,orthogonal,family_test
from inventory import WORK,FAM,check,sha,write
from panel_ranks.ranks import gap_bounds
from scores import confounders

OUT=WORK/"patterns"
X=("upf","fiber")
TARGETS=("heart","fat","tag","lipid","meanCGM","trained_CGM")
BASIS={"separate":X,"pattern":("upf_minus_fiber","upf_plus_fiber")}
TOTAL=4*len(BASIS)*len(TARGETS)*len(s.MODEL)


def rotation(v):
    """Columns UPF minus fibre, UPF plus fibre. Fix rotations before resampling."""
    w=np.array([[1.,1.],[-1.,1.]])
    t=w/(v@w).std(axis=0,ddof=1)
    out=v@t
    check(np.allclose(np.cov(out.T),np.eye(2),atol=1.e-8),"orthogonal marginal axes")
    return out,t


def project(q,x,m,y,g):
    """Two a equations and one b equation. Scales and clipping held fixed."""
    n=len(x)
    units=int(g.max()+1)
    k=q.shape[1]
    data=np.column_stack([x,m,y])
    z=data-q@(q.T@data)
    u,w,out=z[:,:2],z[:,2:4],z[:,4]
    long=z[:,:4]
    check(units>k+4 and np.linalg.cond(long)<1.e5,"identified paths")
    P=np.linalg.solve(u.T@u,u.T)
    R=np.linalg.solve(long.T@long,long.T)
    A=P@w
    coef=R@out
    b=coef[2:]
    paths=A*b
    total=P@out
    joint=paths.sum(1)
    check(np.allclose(coef[:2]+joint,total,atol=1.e-9),"total effect decomposition")
    ia=P.T[:,:,None]*(w-u@A)[:,None,:]
    ib=R[2:].T*(out-long@coef)[:,None]
    ij=P.T*(out-u@total)[:,None]-R[:2].T*(out-long@coef)[:,None]
    check(np.allclose(ij,(ia*b+A*ib[:,None,:]).sum(2),atol=1.e-9),"indirect derivatives")
    pa=family_test(A.ravel(),ia.reshape(n,4),g,units,k+2)[0].reshape(2,2)
    pb=family_test(b,ib,g,units,k+4)[0]
    pj=family_test(joint,ij,g,units,k+4)[0]
    return dict(a=A.tolist(),b=b.tolist(),ab=paths.tolist(),joint=joint.tolist(),
                p=np.maximum(pa,pb).tolist(),pj=pj.tolist(),total=total.tolist(),
                direct=coef[:2].tolist()),ij


def axes(c,raw,g):
    q=orthogonal(c)
    x,m,y=raw[:,:2],raw[:,2:4],raw[:,4]
    u,tx=rotation(x)
    w,tm=rotation(m)
    r,ur=project(q,x,m,y,g)
    z,uz=project(q,u,w,y,g)
    check(np.allclose(np.linalg.solve(tx,r["joint"]),z["joint"]) and
          np.allclose(np.linalg.solve(tx,ur.T).T,uz),"basis invariance")
    check(np.allclose(np.linalg.solve(tx,np.array(r["a"])@tm),z["a"]) and
          np.allclose(np.linalg.solve(tm,r["b"]),z["b"]),"coefficient transformation")
    n=int(g.max()+1)
    contrast=np.array([[1.,1.],[-1.,1.]])
    inf=grouped(uz@contrast,g,n)*np.sqrt(n/(n-1)*(len(x)-1)/(len(x)-q.shape[1]-4))
    return dict(separate=r,pattern=z),inf


def controls(t,cgm,f):
    base=confounders(t,np.ones(len(t),bool),cgm)
    if f is not None:
        base=np.column_stack([base,f])
    cols=[k for k in s.NUTRIENTS+s.BODY if k not in X]
    more=clipped(t[cols].to_numpy(float))
    more=(more-more.mean(0))/np.maximum(more.std(0),1.e-8)
    return base,np.column_stack([base,more,t[s.BEHAV+s.MED].to_numpy(float)])


def fit(d,outcomes,seed,reps=19999):
    valid=s.common_rows(d)
    fam=pd.Index(d[FAM].unique())
    check(d.role.nunique()==1 and d.role.iloc[0] in s.EVAL,"one role")
    rows,columns,raw={},[],{}
    for name,(target,frac) in outcomes.items():
        mask=valid&np.isfinite(target)
        cgm=name in ("meanCGM","trained_CGM")
        if cgm:
            mask &= d.device.notna().to_numpy()
        t=d.loc[mask]
        g,units=pd.factorize(t[FAM])
        check(len(units)>=100,"insufficient families")
        src=t[["upf","fiber","upf_ordinary","fiber_ordinary"]].to_numpy(float)
        v=zscore(clipped(np.column_stack([src,target[mask]])))
        raw[name]=dict(n=len(t),families=len(units),corr=np.corrcoef(v.T).tolist())
        for mode,c in zip(s.MODEL,controls(t,cgm,None if frac is None else frac[mask]),strict=True):
            r,h0=axes(c,v,g)
            rows[name+"/"+mode]=r
            slot=fam.get_indexer(units)
            check(slot.min()>=0,"missing family")
            u=np.zeros((len(fam),2))
            u[slot]=h0
            columns.append(u)
    sd,crit=a.intervals(np.column_stack(columns),seed,reps=reps)
    for r,se in zip(rows.values(),sd.reshape(-1,2),strict=True):
        x,y=r["pattern"]["joint"]
        signed=np.array([x-y,x+y])
        intervals=signed[:,None]+crit*se[:,None]*[-1,1]
        lo,hi=gap_bounds(*intervals)
        check(lo<=abs(x)-abs(y)<=hi,"gap bounds")
        r["absolute_gap"]=dict(estimate=abs(x)-abs(y),bounds=[lo,hi],signed=intervals.tolist())
    return dict(rows=rows,panels=raw,tests=len(sd),critical=crit)


def combine(by_role):
    r,o=[by_role[k]["rows"] for k in s.EVAL]
    paths,joint={},{}
    for label in r:
        for basis,names in BASIS.items():
            u,v=r[label][basis],o[label][basis]
            for i,x in enumerate(names):
                name=label+"/"+basis+"/"+x
                x0,x1=u["joint"][i],v["joint"][i]
                same=x0*x1>0
                q=max(u["pj"][i],v["pj"][i]) if same else 1.
                joint[name]=dict(ab=[x0,x1],p=q)
                for j,m in enumerate(names):
                    both=u["a"][i][j]*v["a"][i][j]>0 and u["b"][j]*v["b"][j]>0
                    p=max(u["p"][i][j],v["p"][i][j]) if both else 1.
                    paths[name+"/"+m]=dict(ab=[u["ab"][i][j],v["ab"][i][j]],p=p)
    check(len(paths)==TOTAL and 2*len(joint)==TOTAL,"denominators")
    all_tests=[*paths.values(),*joint.values()]
    for v,h0 in zip(all_tests,adjusted([z["p"] for z in all_tests]),strict=True):
        v["holm"]=float(h0)
    return dict(paths=paths,joint=joint,tests=len(all_tests))


def prepare():
    t=s.joined()
    d,_,_=s.evaluation_scores(t)
    tr=t.loc[t.role.eq("discovery")]
    y=s.training_panel(tr)
    w=s.learn(tr,y)
    check(s.fingerprint(w)==s.get(s.SAVETO/"checks.json")["recipe"],"discovery recipes")
    names=[k for k in y if s.group(k) in ("lipid","cgm")]
    yy=s.assemble(d,names)
    left,_=h.measurements(d)
    groups=lip.sets(y.filter(regex="^lipid:"))
    tag=lip.ranked_groups(y,yy,{"mean":groups["mean_tag"]})["mean"]
    return d,dict(heart=(left.average.to_numpy(float),None),fat=(d.fatmass.to_numpy(float),None),
                  tag=tag,lipid=s.score_profile(yy,w["lipid","upf"]),
                  meanCGM=(d.meanCGM.to_numpy(float),None),trained_CGM=s.score_profile(yy,w["cgm","upf"]))


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=h.OUT/"estimates.json"
    ref=s.get(parent)
    check(ref["code"]==sha(Path(h.__file__)) and s.check_dirs()==s.get(s.SAVETO/"checks.json")["code"],"source")
    d,y=prepare()
    check(tuple(y)==TARGETS,"targets")
    results={}
    for i,role in enumerate(s.EVAL):
        use=d.role.eq(role).to_numpy()
        view={k:(v[use],None if f is None else f[use]) for k,(v,f) in y.items()}
        r=results[role]=fit(d.loc[use],view,811307+i)
        check(r["panels"]["heart"]["n"]==ref["results"][role]["counts"]["clinic"]["n"],"heart support")
        print(role,"correlations diet and gut",np.round(np.asarray(r["panels"]["heart"]["corr"])[[0,2],[1,3]],4))
        for k,z in r["rows"].items():
            if k.endswith("/basic") or z["absolute_gap"]["bounds"][0]>0:
                print(role,k,"separate%+.4f %+.4f pattern%+.4f %+.4f gap[%+.4f,%+.4f]"%
                      (*z["separate"]["joint"],*z["pattern"]["joint"],*z["absolute_gap"]["bounds"]))
    overall=combine(results)
    print("BOTH MODELS",overall["tests"])
    for table in ("paths","joint"):
        for k,v in overall[table].items():
            if v["holm"]<.05:
                print("%-6s %-64s %+.5f %+.5f H%.4g"%(table,k,*v["ab"],v["holm"]))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),results=results,combined=overall))
    print("PATTERNS VERIFIED",sha(dest))


if __name__=="__main__":
    main()
