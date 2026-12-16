"""Compare training constraints on body size and on the rest of the recorded diet.

Exploratory. Hold the training families, taxa, ridge penalty and evaluation samples
fixed across four score definitions. Also project 200 reference scores matching
the joint constraint's training fit. Repeat outcomes are evaluated separately.
Run with python -B profiles/sharing.py using an existing private workspace.
"""
import os
from pathlib import Path
import sweep as s
import attenuation as a
import lipid_sets as lip

import numpy as np
import pandas as pd
from scipy.linalg import solve
from inventory import WORK, FAM, check, write, sha
from paths import clipped, grouped, orthogonal, zscore, many
from scores import confounders, clr, residual, train_score, apply_score
from specificity.specificity import rotation

DIETS=("fiber","upf")
NUTRIENTS=["fiber","upf","carb","protein","sodium"]
CORE=("usual","body","nutrition","both")
SCORES=(*CORE,"reference")
TARGETS=("fatmass","profile","mean_tag","meanCGM")
OUT=WORK/"constraint_axes"


def train(d, abundance, x, seed, directions=100):
    check(d.role.eq("discovery").all() and len(d)==len(abundance), "discovery only")
    c=confounders(d,np.ones(len(d),bool))
    f=clipped(d[x].to_numpy(float))
    f=residual(c,(f-f.mean())/f.std())
    selected=np.flatnonzero((abundance>0).mean(0)>=.1)
    u=clr(abundance,selected)
    scale=u.std(0)
    check(scale.min()>1.e-9,"training variation")
    z=residual(c,u/scale)
    cols=s.BODY+[k for k in NUTRIENTS if k!=x]
    other=residual(c,zscore(clipped(d[cols].to_numpy(float))))
    n=len(f)
    cross=z.T@other/n
    gram=z.T@z+n*np.eye(z.shape[1])
    base=solve(gram,np.column_stack([z.T@f,cross]),assume_a="pos")
    w=[base[:,0]]
    for sl in [slice(0,len(s.BODY)),slice(len(s.BODY),None),slice(None)]:
        h=cross[:,sl]
        aux=base[:,1:][:,sl]
        lmb=np.linalg.pinv(h.T@aux,rcond=1.e-10,hermitian=True)@(h.T@w[0])
        coef=w[0]-aux@lmb
        check(np.max(abs(h.T@coef))<1.e-8 and np.allclose(gram@coef+h@lmb,z.T@f,atol=1.e-7),
              "constraint or stationarity")
        w.append(coef)
    refs,meta=rotation(z,f,w[0],w[3],seed,directions)
    b=np.column_stack([*w,refs])/scale[:,None]
    standard=train_score(abundance,d[x].to_numpy(float),c)
    score=u@b[:,0]
    check(np.allclose((score-score.mean())/score.std(),apply_score(abundance,standard)),"usual fit")
    meta.update(n=n,taxa=len(selected),columns=cols)
    return selected,b,meta


def training_people(data):
    use=(data.role.eq("discovery")&data[s.BODY+NUTRIENTS].notna().all(1)).to_numpy()
    check(data.groupby(FAM).role.nunique().max()==1,"family overlap")
    return use


def parallel(q,x,m,y):
    """One outcome, many separately fitted intermediate variables. Row derivatives."""
    u=np.column_stack([x,y,m])
    r=u-q@(q.T@u)
    rx,ry,rm=r[:,0],r[:,1],r[:,2:]
    xx=rx@rx
    slopes=rx@rm/xx
    em=rm-rx[:,None]*slopes
    ss=(em**2).sum(0)
    check(min(xx,ss.min())>1.e-9,"singular model")
    b=ry@em/ss
    ey=(ry-rx*(rx@ry/xx))[:,None]-em*b
    ratio=.5/(len(x)-1)
    da=rx[:,None]*em/xx+ratio*(x[:,None]**2-m**2)*slopes
    db=em*ey/ss+ratio*(m**2-y[:,None]**2)*b
    points=np.stack([slopes,b,slopes*b])
    derivatives=np.stack([da,db,b*da+slopes*db])
    check(np.max(np.abs(derivatives.sum(1)))<1.e-8,"derivative centering")
    return points,derivatives


def contrasts(a):
    """Intermediate is the last dimension. Keep sums and differences for magnitudes."""
    usual,body,nut,both=[a[...,i] for i in range(4)]
    return np.stack([body-nut,body+nut,usual-both,both-a[...,4:].mean(-1)],-1)


def summarize(t, y, x, m, c, index):
    g,levels=pd.factorize(t[FAM])
    check(len(levels)>=100,"evaluation support")
    q=orthogonal(c)
    v=zscore(clipped(t[x].to_numpy(float)))
    z=zscore(clipped(m))
    response=zscore(clipped(y))
    point,inf=parallel(q,v,z,response)
    for j in [0,1,2,3,z.shape[1]-1]:
        ref=many(q,v,z[:,j],response,g)
        check(abs(point[2,j]-ref["ab"][0])<1.e-9,"parallel slopes")
    contrasts0,inf0=contrasts(point),contrasts(inf)
    stats={k:{name:float(value) for name,value in zip(SCORES,[*vec[:4],vec[4:].mean()],strict=True)}
           for k,vec in zip(["a","b","ab"],point,strict=True)}
    stats.update(n=len(t),families=len(levels))
    cases=("body_minus_nutrition","body_plus_nutrition","usual_minus_both","both_minus_reference")
    vals={}
    u=[]
    for i,j in [(2,0),(2,1),(2,2),(2,3),(0,3)]:
        k=("a_" if i==0 else "ab_")+cases[j]
        vals[k]=float(contrasts0[i,j])
        u.append(inf0[i,:,j])
    mat=np.zeros((len(index),len(u)))
    slots=index.get_indexer(levels)
    check(np.min(slots)>=0,"unmatched clusters")
    mat[slots]=grouped(np.column_stack(u),g,len(levels))*np.sqrt(len(levels)/(len(levels)-1))
    return stats,vals,mat


def targets(d,y,yy,weights,x):
    lp,f=s.score_profile(yy,weights["lipid",x])
    groups=lip.sets(y)
    tag,tf=lip.ranked_groups(y,yy,{"mean":groups["mean_tag"]})["mean"]
    return {"profile":(lp,f),"mean_tag":(tag,tf),"fatmass":(d.fatmass.to_numpy(float),None),
            "meanCGM":(d.meanCGM.to_numpy(float),None)}


def analyse(role,d,y,yy,weights,scores,seed):
    idx=pd.Index(d.loc[d.role.eq(role),FAM].unique())
    valid=d.role.eq(role).to_numpy() & np.isfinite(d[s.COV].to_numpy(float)).all(1)
    rows,keys,us={},{},[]
    for x in DIETS:
        for name,(outcome,frac) in targets(d,y,yy,weights,x).items():
            ok=valid & np.isfinite(outcome)
            device=name=="meanCGM"
            if device:
                ok &=d.device.notna().to_numpy()
            t=d.loc[ok]
            c=confounders(t,np.ones(len(t),bool),device)
            if frac is not None:
                c=np.column_stack([c,frac[ok]])
            pt,est,u=summarize(t,outcome[ok],x,scores[x][ok],c,idx)
            label=x+"_"+name
            rows[label]=pt
            keys.update({(label,k):v for k,v in est.items()})
            us.append(u)
    sd,crit=a.intervals(np.column_stack(us),seed)
    check(len(sd)==len(TARGETS)*len(DIETS)*5,"multiplicity")
    for ((key,k),v),se in zip(keys.items(),sd,strict=True):
        rows[key][k]=dict(value=v,simultaneous=[float(v-se*crit),float(v+se*crit)])
    from panel_ranks.ranks import gap_bounds
    for k,r in rows.items():
        r["body_vs_nutrition"]=gap_bounds(r["ab_body_minus_nutrition"]["simultaneous"],
                                            r["ab_body_plus_nutrition"]["simultaneous"])
        lo,hi=r["body_vs_nutrition"]
        diff=r["ab_both_minus_reference"]
        print("%s %-14s n%4d ab"% (role,k,r["n"])," ".join("%+.5f"%r["ab"][m] for m in SCORES),
              "B-N[%+.5f,%+.5f] vsRef%+.5f[%+.5f,%+.5f]"%(lo,hi,diff["value"],*diff["simultaneous"]))
    return dict(rows=rows,critical=crit,tests=len(sd))


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    tr,y,d,yy=lip.data_load()
    data=s.joined()
    check(d.index.equals(data.index[data.role.isin(s.EVAL)]),"projection ordering")
    base,names=s.abundance(data)
    fit=training_people(data)
    test=data.role.isin(s.EVAL).to_numpy()
    weights=s.learn(tr,y,["lipid"])
    scores,meta={},{}
    for i,x in enumerate(DIETS):
        sel,w,record=train(data.loc[fit],base[fit],x,20265101+i)
        scores[x]=clr(base[test],sel)@w
        meta[x]=record
        print("FITTED",x,record["n"],record["taxa"],record["error_per_row"],flush=True)
    by_role={k:analyse(k,d,y,yy,weights,scores,20265555+i) for i,k in enumerate(s.EVAL)}
    OUT.mkdir(mode=0o700)
    file=OUT/"estimates.json"
    write(file,dict(code=sha(Path(__file__)),sweep=s.check_dirs(),training=meta,results=by_role))
    print("AXES VERIFIED",sha(file))


if __name__ == "__main__":
    main()
