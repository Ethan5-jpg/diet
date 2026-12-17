"""Compare PE interactions supported by earlier and by post-outcome stool.

Use identical participants and separate within-wave standardizations.
Holding the later stool fixed is a descriptive timing diagnostic only.
It may condition on consequences of PE. A difference is tested directly.
"""
import pe_core as p
import pe_stats as st
import pe_flank as flank
import pe_lipids as lip
import pe_cooked as ck
import serum_refit as boot
import numpy as np
from inventory import check

SEED=705701
DRAWS=1999
CLOCK=("change","conditioned")
TRAITS=("PE","pe_36:3")
AXES=("triad","rectale")


def data(r):
    post=flank.late(r)
    pre=r.raw[r.sel]
    ok=np.isfinite(post).all(1)
    check(r.t.loc[ok].gut2_date.gt(r.t.loc[ok].y1).all(),"future control")
    panels=lip.panels(r)
    v=np.stack([np.log1p(np.c_[w.sum(1),w[:,2]]/.0001) for w in (pre,post)],axis=2)
    x=np.c_[r.t.x_predicted,np.log1p(ck.codes(r.t)[ck.COOK])]
    return r.c,r.d,x,v,{k:panels[k] for k in TRAITS},r.g


def row(c,d,x,z,y):
    one=np.c_[c,d,x,d*x]
    both=np.c_[one,z,z*d[:,None],z*x[:,None]]
    gaps=z*(d*x)[:,None]
    q=st.residual(both,np.c_[gaps,y])
    a,_,rank,_=np.linalg.lstsq(q[:,:2],q[:,-1],rcond=1.e-10)
    check(rank==2,"two timed contrasts")
    return np.r_[a,a[0]+a[1],a[0]-a[1]]


def describe(c,d,x,z,y,g):
    a,_,_=st.moderation(c,x,d,z,y,g,["early","late"])
    b=row(c,d,x,z,y)
    v=[a[k]["gap"] for k in ("early","late")]
    check(np.allclose(b[:2],[q["beta"] for q in v]),"joint identity")
    test=a["contrast"]["early-late"]
    check(np.isclose(test["beta"],b[3]),"timing contrast")
    sep=[st.single(c,x,d,w,y,g)[0]["gap"] for w in z.T]
    return dict(n=len(g),nf=int(g.max()+1),yes=int(d.sum()),cor=float(np.corrcoef(z.T)[0,1]),
                joint=a["joint"],coefs=v,separate=sep,test=test)


def evaluate(args,rng=None,meta=None):
    c,d,x,v,panels,g=args
    j,=boot.indices([g],rng)
    out={}
    for f,name in enumerate(("estimate","cooked")):
        for trait,y in panels.items():
            ok=np.isfinite(v).all(axis=(1,2))&np.isfinite(x[:,f])&np.isfinite(y).all(1)
            i=j[ok[j]]
            pair=p.scaled(y[i])
            raw=p.io.dosage(x[i,f])
            for k,axis in enumerate(AXES):
                z=p.io.dosage(v[i,k])
                for clock in CLOCK:
                    label=".".join((name,trait,axis,clock))
                    w=p.precov(c[i],d[i],pair,clock)
                    a=(w,d[i],raw,z,p.series(pair)[clock])
                    if meta is not None:
                        meta[label]=describe(*a,p.groups(g[i]))
                    for term,value in zip(("early","late","common","difference"),row(*a),strict=True):
                        out[label+"."+term]=float(value)
    return out


def main():
    p.prepare()
    p.result("pe_flank_food")
    p.result("pe_molecular_paths")
    args=data(p.cohort())
    meta={}
    point=evaluate(args,meta=meta)
    check(len(point)==64,"timing comparisons")
    p.st.correct([u["test"] for u in meta.values()],"holm")
    p.st.correct([v for m in meta.values() for v in m["coefs"]],"holm")
    for k,m in meta.items():
        print("PAIR",k,m["n"],m["nf"],m["yes"],p.nums(m["cor"],*[a["beta"] for a in m["separate"]],
              *[q for a in m["coefs"] for q in (a["beta"],a["p"],a["holm"])],
              m["joint"]["p"],m["test"]["p"],m["test"]["holm"]),flush=True)
    keys=list(point)
    mat=np.empty((DRAWS,len(keys)))
    for i in range(DRAWS):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,i]))
        r=evaluate(args,rng)
        mat[i]=[r[k] for k in keys]
    rows=st.summarize(mat,np.array(list(point.values())),keys)
    for k,r in rows.items():
        if k.startswith("cooked.") or r["ci"][0]*r["ci"][1]>0:
            print("PAIRCI",k,p.nums(r["beta"],*r["ci"],*r["sim"]))
    p.write(__file__,dict(meta=meta,rows=rows,draws=DRAWS,seed=SEED),
            ["pe_flank_food","pe_molecular_paths"])


if __name__=="__main__":
    main()
