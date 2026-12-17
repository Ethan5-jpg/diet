"""Check whether averaging over the two ends of an intake contrast hides paths.

Compute a*(b + h*x) at -0.5 and +0.5 of the relevant food SD, with interactions
throughout. Refit the diet models and both path equations in family samples.
Re-use each resampled target family across the one- and two-sample models.
Baseline PE is in both equations. These are conditional statistical products.
"""
import pe_core as p
import pe_stats as st
import pe_paths as paths
import pe_transport as tr
import serum_refit as boot
import numpy as np
from inventory import check

DRAWS=1999
SEED=692801
AXES=("triad",*p.LABELS,"joint")


def ends(mid,mod):
    return mid-.5*mod,mid+.5*mod


def evaluate(r,s,t):
    d,q,trn,_,_,fam,*_=r.parts
    train=p.ex.predictors(q.loc[trn]).to_numpy(float)
    g=p.groups(fam.loc[d.index[trn]])
    y0=d.loc[trn,"fiber"].to_numpy(float)
    test=p.ex.predictors(r.t).to_numpy(float)
    def run(rng=None):
        f,=boot.indices([g],rng)
        i,=boot.indices([s["g"]],rng)
        j,=boot.indices([t["g"]],rng)
        exposure=boot.survey_fit(train,y0,test,f)
        scaled={}
        for mode in tr.MODES:
            u,v=tr.inputs(tr.select(s,i),tr.select(t,j),mode)
            m1,m2=tr.pair(u["m"],v["m"])
            if mode=="cooked":
                a,b=tr.pair(u["q"][:,0],v["q"][:,0])
                k=j[np.isfinite(t["q"][j,0])]
                x=p.io.dosage(t["q"][k,0])
                label="cooked"
            else:
                a=p.io.dosage(u["x"])
                k=j
                x=p.io.dosage(exposure[k])
                label="fiber"
            outcome=p.scaled(v["y"])
            w=p.precov(r.c[k],r.d[k],outcome,"conditioned")
            z=p.io.dosage(v["m"])
            for kind,names in (("triad",["triad"]),("parallel",list(p.LABELS))):
                local=paths.paths(w,v["d"],x,tr.marker(z,kind),outcome[:,1],names)
                ma,mb=tr.marker(m1,kind),tr.marker(m2,kind)
                if mode=="calibrated":
                    _,b=tr.predict(u,v,ma,mb,a)
                aa=tr.a_slopes(u["c"],u["d"],a,ma)
                second=paths.paths(v["full"],v["d"],b,mb,outcome[:,1],names)
                external=tr.products(aa,second,names)
                for tag,data,field in (("within."+label,local,"mediated"),("external."+mode,external,"mod")):
                    for name in (names+["joint"] if len(names)>1 else names):
                        for arm in ("stable","changed","gap"):
                            stem=name+"."+arm+"."
                            pair=ends(data[stem+"mid"],data[stem+field])
                            for side,value in zip(("low","high"),pair,strict=True):
                                scaled[tag+"."+stem+side]=float(value)
        return scaled
    return run


def verify(obs,a,b):
    for key in obs:
        if not key.endswith(".low"):
            continue
        source,exposure,axis,arm,_=key.split(".")
        stem=axis+"."+arm+"."
        mid=(obs[key]+obs[key[:-3]+"high"])/2
        if source=="within":
            ref=a["rows"][exposure+".conditioned."+stem+"mid"]["beta"]
        else:
            ref=b["point"][exposure+".full."+stem+"mid"]
        check(np.isclose(mid,ref),"midpoint replay")
    check(len(obs)==120,"scope")


def main():
    p.prepare()
    a=p.result("pe_paths")
    b=p.result("pe_transport")
    r=p.cohort()
    s,t=tr.get(r)
    run=evaluate(r,s,t)
    obs=run()
    verify(obs,a,b)
    print("START",len(obs),flush=True)
    keys=list(obs)
    draws=np.empty((DRAWS,len(keys)))
    for j in range(DRAWS):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,j]))
        v=run(rng)
        draws[j]=[v[k] for k in keys]
        if (j+1)%400==0:
            print("DRAW",j+1,flush=True)
    rows=st.summarize(draws,np.array(list(obs.values())),keys)
    for label in ("ci","sim"):
        hits=[k for k,v in rows.items() if v[label][0]*v[label][1]>0]
        print("HITS",label,len(hits),hits)
    for k,v in rows.items():
        if (".triad." in k or ".joint." in k or v["ci"][0]*v["ci"][1]>0):
            print("PRODUCT",k,p.nums(v["beta"],*v["ci"],*v["sim"]))
    p.write(__file__,dict(rows=rows,draws=DRAWS,seed=SEED),["pe_paths","pe_transport"])


if __name__=="__main__":
    main()
