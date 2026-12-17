"""Early diary substitution to microbial scores to conditional follow-up PE.

First slope measured in another set of households. For the second equation
predict E(food sources | early quantities, stool, D, PE0, common covariates).
Use measured serum outcomes only. Center on the reference diet and compare
one additional gram of grain with one less gram of vegetable fiber, holding
other sources and total fixed. Refit both samples in each household draw.
These statistical products require transport and calibration assumptions.
"""
import pe_core as p
import pe_grain_early as early
import pe_stats as st
import pe_transport as tr
import pe_paths as paths
import serum_refit as boot
import numpy as np
from inventory import check

SEED=913147
DRAWS=1999
KINDS=("triad","parallel")


def measure(a):
    q=early.rotate(a)
    return q-q.mean(0)


def first(c,d,x,m):
    # Rotate to [G - V]/2, G + V, other. At fixed total the first
    # variable increases by exactly 1 for +1 G and -1 V.
    base=np.c_[c,x[:,1:],x[:,1:]*d[:,None]]
    return tr.a_slopes(base,d,x[:,0],m)


def second(c,d,x,m,y,names):
    # Let the slope of each microbial marker vary with the remaining food
    # amounts and D, even when testing the first source contrast alone.
    w=x[:,1:]
    terms=np.column_stack([w,*[w*z[:,None] for z in m.T]])
    a=np.c_[c,terms,terms*d[:,None]]
    return paths.paths(a,d,x[:,0],m,y,names)


def calibration(s,kind):
    fold=tr.cv.folds(s["g"],SEED)
    truth=np.zeros((len(fold),3))
    pred=np.zeros_like(truth)
    base=np.zeros_like(truth)
    for j in range(tr.cv.FOLDS):
        a,b=tr.select(s,fold!=j),tr.select(s,fold==j)
        u,w=tr.pair(a["m"],b["m"])
        x=early.rotate(a["x"])
        mean=x.mean(0)
        truth[fold==j]=early.rotate(b["x"])-mean
        base[fold==j],pred[fold==j]=tr.predict(a,b,tr.marker(u,kind),tr.marker(w,kind),x-mean)
    return {k:dict(r=float(np.corrcoef(x,y)[0,1]),gain=float(1-np.mean((y-x)**2)/np.mean((b-x)**2)),
                   q2=float(1-np.mean((y-x)**2)/x.var()))
            for k,x,y,b in zip(("tilt","pair","other"),truth.T,pred.T,base.T,strict=True)}


def evaluate(s,t,rng=None):
    i,=boot.indices([s["g"]],rng)
    j,=boot.indices([t["g"]],rng)
    s,t=tr.select(s,i),tr.select(t,j)
    x=measure(s["x"])
    u,w=tr.pair(s["m"],t["m"])
    a=first(s["c"],s["d"],x,u)
    out={}
    for kind,names in (("triad",["triad"]),("parallel",list(p.LABELS))):
        m=tr.marker(w,kind)
        _,f=tr.predict(s,dict(t,c=t["common"]),tr.marker(u,kind),m,x)
        for k,label in (("y","PE"),("y36","363")):
            ok=np.isfinite(t[k]).all(1)
            y=p.scaled(t[k][ok])
            d=t["d"][ok]
            h=np.c_[t["common"][ok],t["c"][ok]]
            if k=="y36":
                h=p.precov(h,d,y,"conditioned")
            b=second(h,d,f[ok],m[ok],y[:,1],names)
            r=tr.products(tr.marker(a,kind),b,names)
            for marker in names:
                for side in ("stable","changed","gap"):
                    key=marker+"."+side+"."
                    for term in ("b","interaction"):
                        r[key+term]=b[key+term]
            for marker in names+(["joint"] if kind=="parallel" else []):
                key=marker+".gap."
                r[key+"low"]=r[key+"mid"]-.5*r[key+"mod"]
                r[key+"high"]=r[key+"mid"]+.5*r[key+"mod"]
            out.update({label+"."+key:float(v) for key,v in r.items()})
    return out


def main():
    p.prepare()
    p.result("pe_grain_early")
    p.result("pe_conditional")
    s,t=early.get(p.cohort(),False)
    # Use the six quantified foods for the conditional mean, as in the
    # transport analysis. The survey-only predictor separately includes types.
    for a in (s,t):
        a["q"]=a["q"][:,:6]
    meta={k:calibration(s,k) for k in KINDS}
    print("N",len(s["g"]),len(t["g"]),int(np.isfinite(t["y36"]).all(1).sum()))
    for k in KINDS:
        for label,w in meta[k].items():
            print("CHECK",k,label,p.nums(w["r"],w["gain"],w["q2"]),flush=True)
    point=evaluate(s,t)
    names=list(point)
    selected=[k for k in names if k.endswith((".mid",".gap.mod",".gap.low",".gap.high"))]
    check(len(selected)==60,"all products")
    draws=np.empty((DRAWS,len(names)))
    for i in range(DRAWS):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,i]))
        w=evaluate(s,t,rng)
        draws[i]=[w[k] for k in names]
        if (i+1)%500==0:
            print("DRAW",i+1,flush=True)
    def summarize(keys):
        return st.summarize(draws[:,[names.index(k) for k in keys]],np.array([point[k] for k in keys]),keys)
    products=summarize(selected)
    # First slopes are identical across endpoints and entered here once.
    firsts=summarize([k for k in names if k.startswith("PE.") and k.endswith(".a")])
    mods=summarize([k for k in names if k.endswith(".gap.interaction")])
    for label,rows in (("A",firsts),("M",mods),("IND",products)):
        print("SCOPE",label,len(rows),*[sum(r[k][0]*r[k][1]>0 for r in rows.values())
                                       for k in ("ci","sim")])
        for k,r in rows.items():
            if (label!="IND" or r["ci"][0]*r["ci"][1]>0 or (k.endswith((".gap.mid",".gap.mod"))
                and (k.startswith("PE.") or (".triad." in k or ".joint." in k)))):
                print(label,k,p.nums(r["beta"],*r["ci"],*r["sim"]))
    p.write(__file__,dict(validation=meta,point=point,first=firsts,moderation=mods,products=products,
        seed=SEED,draws=DRAWS),["pe_grain_early","pe_conditional"])


if __name__=="__main__":
    main()
