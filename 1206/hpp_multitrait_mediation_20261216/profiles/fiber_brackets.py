"""Test intermediate phenotypes on the same participants as CGM and each anchor.

All directions are learned from out-of-fold microbial scores in discovery.
For each triple use the same people, covariates and effective dimension in the
three fits. Evaluate on two disjoint internal panels. These are enrollment
phenotypes with heterogeneous measurement clocks, not longitudinal mediation.
Require simultaneous evidence on both sides to infer a middle position.
    python -B profiles/fiber_brackets.py
"""
import os
from pathlib import Path
import sweep as s
import fiber_calendar as fc
import complexity as cx
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import t as student
from inventory import WORK, FAM, check, sha, write
from paths import clipped, zscore, adjusted, orthogonal, many, grouped
from scores import confounders
from attenuation import associations
from panel_ranks.ranks import gap_bounds

OUT=WORK/"fiber_brackets"
ANCHORS=("lipid","body")
LOW="cgm"
GROUPS=(*s.EVAL,"pooled")
METHODS=("matched","default")
NTRAIN=200
NTEST=100


def panel_data():
    d=s.joined()
    tr=d.loc[d.role.eq("discovery")]
    y=s.training_panel(tr)
    valid=fc.eligible(d)&d.gut_fiber.notna()&d.device.notna()
    a=tr.loc[valid.loc[tr.index]]
    b=d.loc[d.role.isin(s.EVAL)&valid]
    check(not set(a[FAM])&set(b[FAM]) and b.groupby(FAM).role.nunique().max()==1,"family separation")
    items={}
    for tag in s.SOURCES:
        cols=[k for k in y if s.group(k)==tag]
        if not cols:
            continue
        params=s.scale_fit(y.loc[a.index,cols].to_numpy(float))
        if params is None:
            continue
        idx,limits=params
        items[tag]=([cols[i] for i in idx],limits)
    keys=[k for names,_ in items.values() for k in names]
    obs=s.assemble(b,keys)
    check(obs.index.equals(b.index),"evaluation panel")
    matrices={}
    for tag,(names,limits) in items.items():
        matrices[tag]=tuple(s.scale_apply(raw[names].to_numpy(float),limits)
                            for raw in (y.loc[a.index],obs))
    return a,b,matrices


def directions(mats,c,m):
    """Default penalty n, or increase to the smallest default effective dimension."""
    q=orthogonal(c)
    end=m-q@(q.T@m)
    moments=[]
    for block in mats:
        z=block-q@(q.T@block)
        h=z.T@z/len(z)
        spectrum=np.maximum(np.linalg.eigvalsh(h),0.)
        moments.append((h,z.T@end/len(z),spectrum))
    target=min(cx.degrees(sp,1.) for _,_,sp in moments)
    if target<1.e-7:
        return None,None
    models=[]
    info=[]
    for h,b,sp in moments:
        lam=cx.penalty(sp,target)
        check(np.isclose(cx.degrees(sp,lam),target),"dimension match")
        w=np.column_stack([solve(h+v*np.eye(len(h)),b,assume_a="pos") for v in (lam,1.)])
        if np.min(np.linalg.norm(w,axis=0))<1.e-12:
            return None,None
        models.append(w)
        info.append(dict(columns=len(h),df=cx.degrees(sp,1.),lam=lam,target=target))
    return models,info


def gap(v,u,hi,lo):
    """|H|>|L| requires H-L and H+L both positive or both negative."""
    est=np.array([v[hi]-v[lo],v[hi]+v[lo]])
    delta=np.column_stack([u[:,hi]-u[:,lo],u[:,hi]+u[:,lo]])
    se=np.linalg.norm(delta,axis=0)
    check(np.isfinite(se).all(),"contrast variance")
    df=len(u)-1
    tt=est/np.maximum(se,1.e-14)
    # Each sign branch is an intersection, with a Bonferroni union over signs.
    p=min(1.,2.*min(student.sf(tt,df).max(),student.cdf(tt,df).max()))
    crit=student.ppf(1.-.05/8,df)
    limits=np.column_stack([est-crit*se,est+crit*se])
    return dict(delta=float(abs(v[hi])-abs(v[lo])),p=float(p),bounds=gap_bounds(*limits))


def evaluate(t,x,m,y,c):
    g,ids=pd.factorize(t[FAM])
    n=len(t)
    r=dict(n=n,nf=len(ids))
    if len(ids)<NTEST or np.min(np.std(clipped(y),axis=0))<1.e-10:
        return r
    v=zscore(clipped(np.column_stack([x,m,y])))
    q=orthogonal(c)
    pt,inf=associations(q,v)
    ref=many(q,v[:,0],v[:,1],v[:,2:],g)
    check(np.allclose(pt[2],ref["ab"]),"paired product")
    adj=np.sqrt((n-1)/(n-q.shape[1]-2)*len(ids)/(len(ids)-1))
    u=grouped(inf[2],g,len(ids))*adj
    ab=pt[2]
    lower,upper=gap(ab,u,1,0),gap(ab,u,2,1)
    joint=float(ref["joint"][1])
    return dict(**r,a=float(pt[0,1]),b=pt[1].tolist(),ab=ab.tolist(),joint=joint,
                se=np.linalg.norm(u,axis=0).tolist(),lower=lower,upper=upper,
                inside=bool(lower["delta"]>0 and upper["delta"]>0),
                p=max(joint,lower["p"],upper["p"]))


def combined(samples):
    if not all("ab" in samples.get(k,{}) for k in s.EVAL):
        return None
    l,r=[samples[k] for k in s.EVAL]
    same=l["ab"][1]*r["ab"][1]>0
    one=same and l["inside"] and r["inside"]
    both=max(l["joint"],r["joint"]) if same else 1.
    return dict(same=same,intermediate=one,path=both,rank=max(l["p"],r["p"]) if one else 1.)


def trial(a,b,blocks,tags):
    if any(k not in blocks for k in tags):
        return {}
    train,test=([blocks[k][i] for k in tags] for i in (0,1))
    fa,fb=[np.column_stack([item[1] for item in items]) for items in (train,test)]
    dev=fa.min(1)>=s.MIN_FRACTION
    val=fb.min(1)>=s.MIN_FRACTION
    t=a.loc[dev]
    u=b.loc[val]
    count=dict(train=len(t),families=int(t[FAM].nunique()),held=len(u))
    if count["families"]<NTRAIN or u[FAM].nunique()<NTEST:
        return count
    x,m=zscore(clipped(t[["fiber","gut_fiber"]].to_numpy(float))).T
    c=np.column_stack([confounders(t,np.ones(len(t),bool),True),t[s.FOLD].to_numpy(float),fa[dev],x])
    co,info=directions([z[0][dev] for z in train],c,m)
    if co is None:
        return count
    ys=np.stack([z[0][val]@w for z,w in zip(test,co,strict=True)],axis=1)
    fits={method:{} for method in METHODS}
    for role in GROUPS:
        ok=u.role.eq(role).to_numpy() if role in s.EVAL else np.ones(len(u),bool)
        data=u.loc[ok]
        if not len(data):
            continue
        cv=np.column_stack([confounders(data,np.ones(len(data),bool),True),fb[val][ok],
                            data.role.eq("outside").to_numpy(float)])
        for j,method in enumerate(METHODS):
            fits[method][role]=evaluate(data,data.fiber,data.gut_fiber,ys[ok,:,j],cv)
    for z in fits.values():
        z["both"]=combined(z)
    return dict(**count,dimension=info,samples=fits)


def adjust(rows):
    for method in METHODS:
        for group in ("pooled","both"):
            which=[]
            for r in rows.values():
                v=r.get("samples",{}).get(method,{}).get(group)
                if v and ("ab" in v or "path" in v):
                    which.append(v)
            for source,key in (("joint","path"),("p","rank")):
                pv=[v[source if group=="pooled" else key] for v in which]
                for v,h in zip(which,adjusted(pv,size=len(rows)*len(METHODS)*2),strict=True):
                    v[key+"_holm"]=float(h)


def run(a,b,blocks):
    rows={}
    for anchor in ANCHORS:
        for name in s.SOURCES:
            if name in (LOW,anchor):
                continue
            rows[anchor+"."+name]=trial(a,b,blocks,(LOW,name,anchor))
    adjust(rows)
    return rows


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=s.SAVETO/"checks.json"
    check(s.get(parent)["code"]==s.check_dirs(),"sweep")
    a,b,blocks=panel_data()
    rows=run(a,b,blocks)
    print("SETS",list(blocks),"triples",len(rows))
    for method in METHODS:
        for pair,row in rows.items():
            z=row.get("samples",{}).get(method,{})
            v=z.get("both")
            if not v:
                print(method,pair,"limited",row.get("train",0),row.get("held",0))
                continue
            tags=["%d:"%z[r]["n"]+",".join("%+.3f"%b for b in z[r]["ab"]) for r in s.EVAL]
            print(method,pair,*tags,int(v["intermediate"]),"path %.3g rank %.3g pool %.3g"%(
                  v["path_holm"],v["rank_holm"],z["pooled"]["rank_holm"]))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),triples=rows,
                    calendar=sha(Path(fc.__file__)),complexity=sha(Path(cx.__file__))))
    print("BRACKETS VERIFIED",sha(dest))


if __name__=="__main__":
    main()
