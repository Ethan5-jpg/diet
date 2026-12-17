"""Pooled and population-averaged statistical products across history groups.

Two different questions. The common model constrains food and stool slopes
to be equal. The second allows all history and food interactions and averages
the modeled indirect slopes over the actual target distribution. The third
averages at the reference diet instead. The contrast in predicted fiber
sources is +1 gram grain for -1 gram vegetable per 1000 kcal. Cooked portions
are measured on a log-transformed standardized questionnaire scale.
"""
import pe_core as p
import pe_stats as st
import pe_paths as paths
import pe_grain_early as early
import pe_grain_paths as grain
import pe_transport as tr
import serum_refit as boot
import numpy as np
from inventory import check

SEED=160562
DRAWS=1999


def slopes(c,d,x,m,h,e,f,z,y):
    m=np.asarray(m).reshape(len(d),-1)
    z=np.asarray(z).reshape(len(e),-1)
    nx=x.shape[1]
    nm=m.shape[1]
    def fit(a,b,out):
        q=st.residual(a,np.c_[b,out])
        return paths.solve(q[:,:b.shape[1]],q[:,b.shape[1]:])
    # A single slope for each source/marker, adjusting history in both fits.
    aa=fit(np.c_[c,d],x,m)
    bb=fit(np.c_[h,e,f],z,y)[:,0]
    common=aa[0]*bb
    # The fully crossed model has group-specific food, marker and product
    # terms and common covariates. At the empirical exposure distribution,
    # use a separate average for each level of history.
    a=fit(np.c_[c,d],np.c_[x,x*d[:,None]],m).reshape(2,nx,nm)
    q=np.c_[f,z,(f[:,:,None]*z[:,None,:]).reshape(len(f),-1)]
    b=fit(np.c_[h,e],np.c_[q,q*e[:,None]],y).reshape(2,-1)
    center=np.zeros(nm)
    average=np.zeros(nm)
    for i in (0,1):
        aj=a[0,0]+i*a[1,0]
        t=b[0]+i*b[1]
        bj=t[nx:nx+nm]
        hj=t[nx+nm:].reshape(nx,nm)
        share=(e==i).mean()
        center+=share*aj*bj
        average+=share*aj*(bj+f[e==i].mean(0)@hj)
    return dict(common=common,reference=center,average=average),aa[0],bb


def evaluate(s,t,rng=None):
    i,=boot.indices([s["g"]],rng)
    j,=boot.indices([t["g"]],rng)
    out={}
    for mode in ("cooked","swap","vegetable"):
        a,b=tr.inputs(tr.select(s,i),tr.select(t,j),mode)
        u,w=tr.pair(a["m"],b["m"])
        if mode=="cooked":
            x,f=tr.pair(a["q"][:,:1],b["q"][:,:1])
        elif mode=="vegetable":
            x=a["x"]-a["x"].mean(0)
        else:
            x=grain.measure(a["x"])
        for kind,names in (("triad",["triad"]),("parallel",list(p.LABELS))):
            m,z=tr.marker(u,kind),tr.marker(w,kind)
            if mode!="cooked":
                _,f=tr.predict(a,dict(b,c=b["common"]),m,z,x)
            for key,tag in (("y","PE"),("y36","363")):
                ok=np.isfinite(b[key]).all(1)
                e=b["d"][ok]
                pair=p.scaled(b[key][ok])
                h=np.c_[b["common"][ok],b["c"][ok]]
                if key=="y36":
                    h=p.precov(h,e,pair,"conditioned")
                prod,aa,bb=slopes(a["c"],a["d"],x,m,h,e,f[ok],z[ok],pair[:,1])
                for k,name in enumerate(names):
                    prefix=".".join((mode,tag,name))
                    for term,v in dict(**prod,a=aa,b=bb).items():
                        out[prefix+"."+term]=float(v[k])
                if len(names)>1:
                    for term,v in prod.items():
                        out[".".join((mode,tag,"joint",term))]=float(v.sum())
    return out


def main():
    p.prepare()
    prior=p.result("pe_grain_paths")["point"]
    s,t=early.get(p.cohort(),False)
    for a in (s,t):
        a["q"]=a["q"][:,:6]
    obs=evaluate(s,t)
    for tag,k in (("PE","y"),("363","y36")):
        wt=t["d"][np.isfinite(t[k]).all(1)].mean()
        for m in ("triad",*p.LABELS,"joint"):
            base=tag+"."+m
            mid=prior[base+".stable.mid"]+wt*prior[base+".gap.mid"]
            check(np.isclose(obs["swap."+base+".reference"],mid),"weighted product")
    names=list(obs)
    keys=[k for k in names if k.endswith((".reference",".common",".average"))]
    check(len(keys)==90,"all pooled estimates")
    mat=np.empty((DRAWS,len(names)))
    for i in range(DRAWS):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,i]))
        w=evaluate(s,t,rng)
        mat[i]=[w[k] for k in names]
        if (i+1)%500==0:
            print("DRAW",i+1,flush=True)
    def summarize(keys):
        return st.summarize(mat[:,[names.index(k) for k in keys]],np.array([obs[k] for k in keys]),keys)
    rows=summarize(keys)
    legs=summarize([k for k in names if k.endswith(".b") or (".PE." in k and k.endswith(".a"))])
    for label,v in (("LEG",legs),("IND",rows)):
        print("FAMILY",label,len(v),*[sum(a[q][0]*a[q][1]>0 for a in v.values()) for q in ("ci","sim")])
        for k,a in v.items():
            if (a["ci"][0]*a["ci"][1]>0 or
                (".PE." in k and (".triad." in k or ".joint." in k or ".rectale." in k))):
                print(label,k,p.nums(a["beta"],*a["ci"],*a["sim"]))
    p.write(__file__,dict(rows=rows,legs=legs,point=obs,draws=DRAWS,seed=SEED),["pe_grain_paths"])


if __name__=="__main__":
    main()
