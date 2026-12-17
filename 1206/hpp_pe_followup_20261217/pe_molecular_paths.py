"""Ordered path decomposition for every individual PE in the panel.

Keep prior reported cooked vegetables as exposure, never the post-blood
diary. Draw whole households once per replicate across all molecules.
Standardize within each measured subset and repeat this in every draw.
"""
import pe_core as p
import pe_stats as st
import pe_hot_markers as hm
import pe_paths as path
import pe_cooked as ck
import serum_refit as boot
from inventory import check
import numpy as np

SEED=451379
DRAWS=1999


def evaluate(c,g,d,x,raw,panels,rng=None):
    index,=boot.indices([g],rng)
    out={}
    for key,y in panels.items():
        ok=np.isfinite(x)&np.isfinite(y).all(1)
        i=index[ok[index]]
        z=p.io.dosage(raw[i])
        a=p.io.dosage(x[i])
        b=p.scaled(y[i])
        for phase in ("change","conditioned"):
            v=p.precov(c[i],d[i],b,phase)
            u=p.series(b)[phase]
            for m,names in ((z[:,0],["triad"]),(z[:,1:],p.LABELS)):
                row=path.paths(v,d[i],a,m,u,names)
                out.update({key+"."+phase+"."+k:w for k,w in row.items()})
    return out


def main():
    p.prepare()
    q=p.result("pe_hot_markers")["rows"]
    p.result("pe_paths")
    r=p.cohort()
    panels={k:v for k,v in hm.endpoints(r).items() if k.startswith("pe_")}
    x=np.log1p(ck.codes(r.t)[ck.COOK])
    raw=np.c_[r.a.raw[r.sel,3],np.log1p(r.raw[r.sel]/.0001)]
    args=r.c,r.g,r.d,x,raw,panels
    obs=evaluate(*args)
    for k in panels:
        for phase in ("change","conditioned"):
            ref=q["form."+k+"."+phase]
            for name in ["triad",*p.LABELS]:
                b=(ref[name] if name=="triad" else ref["joint"][name]["gap"])["beta"]
                check(np.isclose(obs[k+"."+phase+"."+name+".gap.interaction"],b),"interaction identity")
    keys=[k for k in obs if k.endswith((".mid",".gap.mediated"))]
    check(len(panels)==5 and len(keys)==200,"molecule paths")
    print("START",len(keys),flush=True)
    a=np.empty((DRAWS,len(keys)))
    for j in range(DRAWS):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,j]))
        v=evaluate(*args,rng)
        a[j]=[v[k] for k in keys]
        if (j+1)%400==0:
            print("DRAW",j+1,flush=True)
    rows=st.summarize(a,np.array([obs[k] for k in keys]),keys)
    for tag in ("ci","sim"):
        hits=[k for k,r in rows.items() if r[tag][0]*r[tag][1]>0]
        print("EXCLUDES",tag,len(hits),hits)
    for k,r in rows.items():
        if r["ci"][0]*r["ci"][1]>0 or (".gap." in k and (".triad." in k or ".joint." in k)):
            print("EFFECT",k,p.nums(r["beta"],*r["ci"],*r["sim"]))
    p.write(__file__,dict(point=obs,rows=rows,draws=DRAWS,seed=SEED),["pe_hot_markers","pe_paths"])


if __name__=="__main__":
    main()
