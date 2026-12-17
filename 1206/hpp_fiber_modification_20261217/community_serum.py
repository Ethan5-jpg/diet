"""Stress test the six-axis serum signal against an external stool basis.

Within-sample composition PCs and PCs fit only in prior training families
use the same implementation. Principal angles quantify overlap in the
evaluation cohort. Test the entire product block and a rotation-invariant
sum of indirect contrasts via six axes. PCs, fiber calibration, lab scores
and scales are held fixed for conditional family resampling. This does
not remove the selection of the model from the earlier analysis.
"""
import study_io as io
import panels as pa
import curve_panel as cp
import interaction_stats as st
import locked_cv as cv
import decompose as de
import serum_refit as h
import numpy as np
from inventory import check,FAM
from paths import orthogonal

SEED=351178
DRAWS=1999


def overlap(u,v):
    a=orthogonal(u-u.mean(0))
    b=orthogonal(v-v.mean(0))
    r=np.linalg.svd(a.T@b,compute_uv=False)
    return dict(cosines=r.tolist(),shared=float(np.mean(r*r)))


def contrasts(c,x,pc,y):
    # Linear X -> M. A spline main effect for X belongs to the outcome
    # nuisance model. The high-minus-low indirect contrast is a.T @ d.
    q=orthogonal(c)
    mat=np.c_[x,pc]
    r=mat-q@(q.T@mat)
    a=(r[:,0]@r[:,1:])/(r[:,0]@r[:,0])
    q=orthogonal(np.c_[c,cp.basis(x)])
    mat=np.c_[pc,x[:,None]*pc,y]
    r=mat-q@(q.T@mat)
    b,d=np.split(de.coefficients(r[:,:-1],r[:,-1]),2)
    product=a@d
    mid=a@b
    return dict(mid=mid,low=mid-.5*product,high=mid+.5*product,mediated=product)


def phases(c,y):
    return dict(prior=(c,y[:,0]),follow=(c,y[:,1]),change=(c,y[:,1]-y[:,0]),
                conditioned=(np.c_[c,y[:,0]],y[:,1]))


def prepare():
    a,t,(_,_,_,parts),ab=pa.serum()
    d,_,_,_,_,family,taxa,_,_,fit=parts
    check(not set(family.loc[d.index[fit]])&set(t[FAM]),"external basis families")
    other,fields=io.s.abundance(d)
    check(fields==taxa,"taxa")
    train=other[fit]
    together=np.vstack([train,ab])
    ix=np.arange(len(together))<len(train)
    raw={"local":cv.pcs(ab,np.ones(len(t),bool),12),"external":cv.pcs(together,ix,12)[~ix]}
    old=cv.pcs(ab,np.ones(len(t),bool),6)
    check(overlap(raw["local"][:,:6],old)["shared"]>.999999,"local space")
    meta=dict(train=len(train),families=int(family.loc[d.index[fit]].nunique()),n=len(t),nf=a.nf,
              overlap=overlap(old,raw["external"][:,:6]))
    return a,raw,meta


def check_models(a,axes):
    x=io.dosage(a.raw[:,0])
    rng=np.random.default_rng(SEED)
    rows={}
    for model in ("basic","full"):
        c=a.controls[model]
        for time,(design,y) in phases(c,a.y).items():
            for which,pc in axes.items():
                for n in (3,6,12):
                    m=pc[:,:n]
                    z=np.c_[design,cp.basis(x),m]
                    r=cp.joint(z,x[:,None]*m,y,a.groups,rng)
                    rows[".".join((model,time,which,str(n)))]=r
            # Test whether either block adds to the other, adjusting
            # for both sets of main effects.
            u,v=(pc[:,:6] for pc in axes.values())
            q=np.c_[design,cp.basis(x),u,v]
            for key,m,w in (("local_given_external",u,v),("external_given_local",v,u)):
                r=cp.joint(np.c_[q,x[:,None]*w],x[:,None]*m,y,a.groups,rng)
                rows[".".join((model,time,key,"6"))]=r
    tests=list(rows.values())
    hits=int(st.correct(tests,"holm"))
    second=[{"p":r["score_p"]} for r in tests]
    signs=int(st.correct(second,"holm"))
    for r,w in zip(tests,second,strict=True):
        r["score_holm"]=w["holm"]
    return dict(tests=len(rows),rows=rows,hits=hits,signs=signs)


def path(a,axes):
    def run(idx):
        x=io.dosage(a.raw[:,0])[idx]
        out={}
        for source,pc in axes.items():
            v=pc[idx,:6]
            for model in ("basic","full"):
                c=a.controls[model][idx]
                y=a.y[idx]
                for time,(cov,z) in phases(c,y).items():
                    if time=="change":
                        continue
                    r=contrasts(cov,x,v,z)
                    out.update({".".join((source,model,time,k)):q for k,q in r.items()})
                prefix=source+"."+model+"."
                for k in ("mid","low","high","mediated"):
                    out[prefix+"change."+k]=out[prefix+"follow."+k]-out[prefix+"prior."+k]
        return out
    pt=run(np.arange(len(a.groups)))
    keys=[k for k in pt if k.endswith((".mediated",".mid")) and ".prior." not in k]
    rng=np.random.default_rng(SEED+1)
    values=[]
    for i in range(DRAWS):
        ix,=h.indices([a.groups],rng)
        values.append(run(ix))
        if i%500==0:
            print("DRAW",i+1,flush=True)
    return de.summary(pt,values,keys)


def main():
    io.preflight()
    parent=io.result("curve_panel")["rows"]
    a,axes,meta=prepare()
    print("SHARED",meta,flush=True)
    result=check_models(a,axes)
    print("GRID",result["tests"],result["hits"],result["signs"])
    for name,r in result["rows"].items():
        model,stage,source,n=name.split(".")
        if model=="basic" and n=="6" and source=="local":
            old=parent["serum."+stage+".community"]["p"]
            check(np.isclose(old,r["p"]),"local joint test")
        if n=="6" or r["p"]<.005:
            print(name,*[round(r[k],6) for k in ("p","score_p","holm","score_holm")])
    res=path(a,axes)
    for k,r in res["rows"].items():
        if "sim" in r and (".basic." in k or r["ci"][0]*r["ci"][1]>0):
            print(k,*[round(v,6) for v in (r["value"],*r["ci"],*r["sim"])])
    io.save(__file__,dict(seed=SEED,meta=meta,tests=result,paths=res),
            ["panels.py","interaction_stats.py","locked_cv.py","decompose.py","curve_panel.py",
             "dxa_timing.py","dxa_regions.py","lysope_detail.py","lysope_specificity.py","class_shift.py",
             "diary_tg.py","history_panel.py","multi_score.py"],["curve_panel"])


if __name__=="__main__":
    main()
