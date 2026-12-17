"""Separate average intake and change using reconstructed earlier intake.

Only a retrospective comparison. The later diary usually follows the PE
sample. We cannot recover the five years before the initial report. Use
the observed reference-pair SD for each derived predictor, and refit the
baseline calibration in every household draw. Keep both terms in the model.
"""
import pe_core as p
import pe_direction as dr
import pe_stats as st
import pe_lipids as lip
import serum_refit as boot
import numpy as np
from inventory import check

SEED=750341
DRAWS=1999
TRAITS=("PE","pe_36:3")
KINDS=("survey","both")


def rotate(s,t,j,kind):
    start=dr.fit(s,t,j,kind,direction=False)
    reference=np.c_[s["a"][:,j],s["b"][:,j,0]]
    target=np.c_[start,t["b"][:,j,0]]
    limits=np.quantile(reference.ravel(),[.01,.99])
    def axes(a):
        v=np.clip(a,*limits)
        return np.c_[v.mean(1),v[:,1]-v[:,0]]
    actual=axes(reference)
    sd=actual.std(0,ddof=1)
    check(np.min(sd)>1.e-6,"two measured scales")
    w=(axes(target)-actual.mean(0))/sd
    return w,sd


def fit(c,d,z,x,y,more=False):
    # Equivalent to fitting both dated exposure products with all lower
    # terms. The change interaction holds the midpoint fixed and vice versa.
    v=np.c_[c,d,z,z*d,x,d[:,None]*x,z[:,None]*x]
    terms=x*(z*d)[:,None]
    a=st.residual(v,np.c_[terms,y])
    b,_,rank,_=np.linalg.lstsq(a[:,:2],a[:,2],rcond=1.e-10)
    check(rank==2,"identifiable diet axes")
    if more:
        corr=np.corrcoef(a[:,:2].T)[0,1]
        return b,dict(residual_r=float(corr),vif=float(1./(1.-corr**2)))
    return b,None


def inputs(r):
    s,_,t,i=dr.data(r,False)
    v=lip.panels(r)
    panels={k:v[k][i] for k in TRAITS}
    check(all(np.isfinite(a).all() for a in panels.values()),"matched traits")
    check(np.array_equal(t["d"],r.d[i]) and np.array_equal(t["g"],p.groups(r.g[i])),"paired rows")
    return s,t,r.c[i],r.a.raw[r.sel,3][i],panels


def evaluate(args,rng=None,meta=None):
    source,target,c,raw,panels=args
    i,=boot.indices([source["g"]],rng)
    j,=boot.indices([target["g"]],rng)
    s=dr.subset(source,i)
    t=dr.subset(target,j)
    d=t["d"]
    z=p.io.dosage(raw[j])
    out={}
    for k,label in enumerate(dr.NAMES):
        for kind in KINDS:
            x,sd=rotate(s,t,k,kind)
            for trait,pair in panels.items():
                y=p.scaled(pair[j])
                for clock in ("change","conditioned"):
                    name=".".join((label,kind,trait,clock))
                    a=p.precov(c[j],d,y,clock)
                    b,info=fit(a,d,z,x,p.series(y)[clock],meta is not None)
                    if meta is not None:
                        meta[name]=dict(**info,units=sd.tolist(),n=len(d),
                            xcor=float(np.corrcoef(x.T)[0,1]),observed_sd=x.std(0,ddof=1).tolist())
                    for q,w in zip(("level","shift"),b,strict=True):
                        out[name+"."+q]=float(w)
    return out


def main():
    p.prepare()
    p.result("pe_direction")
    p.result("pe_matched_pe")
    a=inputs(p.cohort())
    meta={}
    obs=evaluate(a,meta=meta)
    keys=list(obs)
    check(len(keys)==48,"retrospective models")
    for k,b in meta.items():
        if ".PE.change" in k:
            print("AXES",k,b["n"],p.nums(*b["units"],*b["observed_sd"],b["xcor"],b["residual_r"],b["vif"]),flush=True)
    mat=np.empty((DRAWS,len(keys)))
    for i in range(DRAWS):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,i]))
        r=evaluate(a,rng)
        mat[i]=[r[k] for k in keys]
    rows=st.summarize(mat,np.array(list(obs.values())),keys)
    for k,b in rows.items():
        print("RETRO",k,p.nums(b["beta"],*b["ci"],*b["sim"]))
    p.write(__file__,dict(meta=meta,rows=rows,seed=SEED,draws=DRAWS),
            ["pe_direction","pe_matched_pe"])


if __name__=="__main__":
    main()
