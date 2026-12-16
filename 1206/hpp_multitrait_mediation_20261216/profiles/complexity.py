"""Compare serum and glucose panels for a high-UPF, low-fibre exposure.

Train both outcome scores on exactly the same discovery records with the
same out-of-fold gut target. In addition to a fixed ridge penalty, match
the effective degrees of freedom of the two training fits. Random serum
subsets of the size of CGM are a sensitivity check with no subset selection.
Paired inference is conditional on the fitted weights and exposure scales.
    python -B profiles/complexity.py
"""
from pathlib import Path
import os
import sweep as s
import attenuation as a
import split_diet as split
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import brentq
from inventory import WORK,FAM,check,sha,write
from paths import adjusted,orthogonal,zscore,clipped,many,grouped
from scores import confounders,apply_score
from panel_ranks.ranks import gap_bounds

OUT=WORK/"complexity"
BOUNDS=("upf","upf_high")
METHODS=("default","matched")
NSETS=200
SEED=314820


def fit_score(tr,d,base,held,x):
    """Each family is left out of its own dietary scaling and gut fitting."""
    check(tr.role.eq("discovery").all() and d.role.isin(s.EVAL).all() and
          not set(tr[FAM])&set(d[FAM]) and tr.groupby(FAM).cv_fold.nunique().max()==1,"family split")
    xx=tr[[x,"fiber"]].to_numpy(float)
    test=d[[x,"fiber"]].to_numpy(float)
    check(np.isfinite(xx).all() and np.isfinite(test).all(),"complete intake")
    cv=tr.cv_fold.to_numpy(int)
    check(set(cv)==set(range(5)),"folds")
    oof=np.full(len(tr),np.nan)
    for k in range(5):
        use=cv!=k
        labels=xx[use]
        fit=split.train(tr.loc[use],base[use],labels,split.calibration(labels))
        oof[~use]=apply_score(base[~use],fit)
    cal=split.calibration(xx)
    model=split.train(tr,base,xx,cal)
    check(np.isfinite(oof).all(),"OOF score")
    return (np.column_stack([split.axes(xx,cal),oof]),
            np.column_stack([split.axes(test,cal),apply_score(held,model)]))


def degrees(spectrum,penalty):
    return float(np.sum(spectrum/(spectrum+penalty)))


def penalty(spectrum,target):
    """Only add shrinkage. The smaller default effective dimension is the target."""
    check(0<target<=degrees(spectrum,1.)+1.e-10,"target not feasible")
    if abs(degrees(spectrum,1.)-target)<1.e-10:
        return 1.
    high=2.
    while degrees(spectrum,high)>target:
        high*=2
    return brentq(lambda r:degrees(spectrum,r)-target,1.,high)


def train(v,w,m,c,subsets):
    q=orthogonal(c)
    r=m-q@(q.T@m)
    moments=[]
    for x in [v,w]:
        z=x-q@(q.T@x)
        G=z.T@z/len(x)
        spec=np.maximum(np.linalg.eigvalsh(G),0.)
        moments.append((G,z.T@r/len(x),spec))
    goal=min(degrees(k,1.) for _,_,k in moments)
    projections=[]
    shrink=[]
    def coef(g,b,lam):
        return solve(g+lam*np.eye(len(g)),b,assume_a="pos")
    for raw,(g,b,k) in zip([v,w],moments,strict=True):
        lam=penalty(k,goal)
        beta=np.column_stack([coef(g,b,j) for j in [1.,lam]])
        check(np.allclose(beta[:,0],s.ridge_direction(raw,m,c)),"regularization replay")
        check(abs(degrees(k,lam)-goal)<1.e-7,"effective dimensions")
        projections.append(beta)
        shrink.append(dict(default=degrees(k,1.),penalty=lam,matched=degrees(k,lam)))
    a0,b0,_=moments[0]
    sub=np.zeros((len(b0),len(subsets)))
    for j,idx in enumerate(subsets):
        check(len(set(idx))==len(idx)==w.shape[1],"subsampling without replacement")
        sub[idx,j]=coef(a0[np.ix_(idx,idx)],b0[idx],1.)
    return (*projections,sub,shrink)


def calibration(t,v,w,c,axes,subsets):
    check(t.role.eq("discovery").all(),"training data")
    z=zscore(clipped(axes))
    cc=np.column_stack([c,t[s.FOLD].to_numpy(float),z[:,:2]])
    return train(v,w,z[:,2],cc,subsets)


def run_role(t,v,w,c,exposures,weights,seed,reps=19999):
    check(t.role.nunique()==1 and t.role.iloc[0] in s.EVAL,"evaluation")
    g,ids=pd.factorize(t[FAM])
    check(len(ids)>=100,"matched families")
    keys=[k for k in s.BODY+s.NUTRIENTS if k not in ("upf","fiber")]
    more=clipped(t[keys].to_numpy(float))
    more=(more-more.mean(0))/np.maximum(more.std(0),1.e-8)
    rich=np.column_stack([more,t[s.BEHAV+s.MED].to_numpy(float)])
    rows,columns,random={},[],{}
    for key in BOUNDS:
        left,right,sub,_=weights[key]
        y=zscore(clipped(np.column_stack([v@left,w@right,v@sub])))
        x,plus,m=zscore(clipped(exposures[key])).T
        for mode,cc in zip(s.MODEL,[c,np.column_stack([c,rich])],strict=True):
            q=orthogonal(np.column_stack([cc,plus]))
            r=many(q,x,m,y,g)
            pt,inf=a.associations(q,np.column_stack([x,m,y[:,:4]]))
            check(np.allclose(pt[2],r["ab"][:4]),"independent product")
            mat=grouped(inf[2],g,len(ids))*np.sqrt(len(ids)/(len(ids)-1)*(len(t)-1)/(len(t)-q.shape[1]-2))
            stem=key+"/"+mode
            gaps=np.abs(r["ab"][4:])-abs(r["ab"][2])
            random[stem]=dict(lipid=np.quantile(r["ab"][4:],[.025,.5,.975]).tolist(),
                              gap=np.quantile(gaps,[.025,.5,.975]).tolist(),positive=int((gaps>0).sum()))
            for j,method in enumerate(METHODS):
                a0,b0=r["ab"][[j,2+j]]
                rows[stem+"/"+method]=dict(ab=[float(a0),float(b0)],a=float(r["a"]),
                    b=r["b"][[j,2+j]].tolist(),joint=r["joint"][[j,2+j]].tolist(),
                    signed=[float(a0-b0),float(a0+b0)],gap=float(abs(a0)-abs(b0)))
                columns.extend([mat[:,j]-mat[:,j+2],mat[:,j]+mat[:,j+2]])
    sd,crit=a.intervals(np.column_stack(columns),seed,reps=reps)
    for row,se in zip(rows.values(),sd.reshape(-1,2),strict=True):
        bounds=np.asarray(row["signed"])[:,None]+crit*se[:,None]*[-1,1]
        row["bounds"]=gap_bounds(*bounds)
        check(row["bounds"][0]<=row["gap"]<=row["bounds"][1],"paired gap")
    return dict(n=len(t),families=len(ids),rows=rows,random=random,critical=crit,contrasts=len(sd))


def combine(results):
    r,o=[results[k]["rows"] for k in s.EVAL]
    pairs={}
    for key,u in r.items():
        v=o[key]
        for i,label in enumerate(("lipid","cgm")):
            p=max(u["joint"][i],v["joint"][i]) if min(u["a"],v["a"],u["b"][i],v["b"][i])>0 else 1.
            pairs[key+"/"+label]=dict(p=p)
    for r,h in zip(pairs.values(),adjusted([t["p"] for t in pairs.values()]),strict=True):
        r["holm"]=float(h)
    return pairs


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=split.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(split.__file__)) and
          s.check_dirs()==s.get(s.SAVETO/"checks.json")["code"],"diary code")
    data=s.joined()
    tr=data.loc[data.role.eq("discovery")]
    d=data.loc[data.role.isin(s.EVAL)]
    y=s.training_panel(tr)
    specs=s.learn(tr,y,["lipid","cgm"])
    chosen=[specs[k,"upf"] for k in ("lipid","cgm")]
    names=[j for fields,*_ in chosen for j in fields]
    raw=s.assemble(d,names)
    panels=[]
    for frame in (y,raw):
        (a0,f1),(b0,f2)=[s.scale_apply(frame[list(cols)].to_numpy(float),lim) for cols,lim,*_ in chosen]
        panels.append((a0,b0,np.column_stack([f1,f2])))
    (v,w,f),(v1,w1,f0)=panels
    check(v.shape[1]>w.shape[1],"widths")
    def prep(t,f):
        flag=t.device.notna().to_numpy()&(f.min(1)>=s.MIN_FRACTION)
        c=np.column_stack([confounders(t,np.ones(len(t),bool),True),f])
        return flag,c
    take,c=prep(tr,f)
    use,hold=prep(d,f0)
    use &= np.isfinite(d[s.COV].to_numpy(float)).all(1)
    check(tr.loc[take,FAM].nunique()>=200,"training support")
    print("PAIR",int(take.sum()),v.shape[1],w.shape[1],flush=True)
    ab=s.abundance(data)[0]
    rng=np.random.default_rng(SEED)
    subsets=[np.sort(rng.choice(v.shape[1],w.shape[1],replace=False)) for _ in range(NSETS)]
    check(len({tuple(r) for r in subsets})==len(subsets),"subsets")
    weights,held={},{}
    for name in BOUNDS:
        tr0,held[name]=fit_score(tr,d,ab[data.role.eq("discovery")],ab[data.role.isin(s.EVAL)],name)
        z=weights[name]=calibration(tr.loc[take],v[take],w[take],c[take],tr0[take],subsets)
        print("FITS",name,z[-1])
    results={}
    for i,role in enumerate(s.EVAL):
        sel=use&d.role.eq(role).to_numpy()
        u=results[role]=run_role(d.loc[sel],v1[sel],w1[sel],hold[sel],
              {k:r[sel] for k,r in held.items()},weights,SEED+1+i)
        print("SUPPORT",role,u["n"],u["families"])
        for k,row in u["rows"].items():
            print("%-23s %+.5f %+.5f gap%+.5f [%+.5f,%+.5f]"%(k,*row["ab"],row["gap"],*row["bounds"]))
        for k,row in u["random"].items():
            print("EQUAL WIDTH",k,row["positive"],"of",NSETS,"gap[%+.5f,%+.5f,%+.5f]"%tuple(row["gap"]))
    pairs=combine(results)
    print("REPLICATED",[(k,round(r["holm"],6)) for k,r in pairs.items() if r["holm"]<.05])
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),seed=SEED,subsets=NSETS,
                    training=int(take.sum()),dimensions=[v.shape[1],w.shape[1]],
                    penalty={k:r[-1] for k,r in weights.items()},results=results,pairs=pairs))
    print("COMPLEXITY VERIFIED",sha(dest))


if __name__=="__main__":
    main()
