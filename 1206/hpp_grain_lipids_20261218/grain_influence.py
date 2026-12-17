"""Reassess all exposure-by-taxon modifications allowing for high leverage.

The primary survey-molecule screen used clustered CR1. Keep exactly the
same model rows. Compare delete-one-family jackknife, restricted sign
scores, and synchronized maximum score across all eligible hypotheses.
"""
import gbase as g
import gserum as a
import gresample as r
from gbase import p,check
import numpy as np
import pandas as pd

SEED=20261218
DRAWS=49999


def assess(v,source,old,draws):
    groups=p.groups(v["family"])
    sums=int(groups.max()+1)
    single=[]
    pair=[]
    rows={}
    together={}
    for key,item in old["rows"].items():
        k,lipid=key.split("|")
        y=v[source][lipid]
        c,x,m,h,ys=a.model_input(v,k,y)
        ok=np.isfinite(y).all(1)&v["x"][k].notna().to_numpy()
        gi,labels=pd.factorize(groups[ok])
        check(np.array_equal(h,gi),"consistent household")
        base=np.c_[c,x,m,ys[:,0]]
        term=m*x[:,None]
        b,u,loo=r.delete(base,term,ys[:,1],h)
        sm,both=r.single_and_joint(base,term,ys[:,1],h)
        for j,name in enumerate(g.SPECIES):
            pred=item["taxa"][name]["modify"]
            check(np.isclose(b[j],pred["beta"]),"same interaction")
            z=p.st.interval(b[j],u[:,j])
            z.update(n=len(h),raw=pred["p"],oldq=pred["q"],oldholm=pred["holm"],
                     range=[float(loo[:,j].min()),float(loo[:,j].max())])
            rows[key+"|"+name]=z
        together[key]=dict(**p.st.wald(b,u),n=len(h),raw=item["interaction"]["p"],oldq=item["interaction"]["q"])
        for arr,w in ((single,sm),(pair,both)):
            mat=np.zeros((sums,2))
            mat[labels]=w
            arr.append(mat)
    info={}
    for name,tests,arr,dim in (("component",rows,single,1),("pair",together,pair,2)):
        z=list(tests.values())
        cnt=a.correct(z,old["family"]*(3-dim))
        raw,adj=r.signs(np.hstack(arr),SEED,draws,dim)
        info[name]=dict(jackknife=cnt,score=int((raw<.05).sum()),maximum=int((adj<.05).sum()))
        print("SENS",source,name,info[name],flush=True)
        for v0,w,k in zip(z,raw,adj):
            v0.update(score=float(w),maximum=float(k))
        for i,(label,t) in enumerate(sorted(tests.items(),key=lambda x:x[1]["p"])):
            if i<4 or t["oldq"]<.05 or t["maximum"]<.1 or t["q"]<.1:
                print("JK",label,t["n"],g.show(t["raw"],t["p"],t["q"],t["holm"],t["score"],t["maximum"],
                    *([t["beta"],*t["ci"],*t["range"]] if "range" in t else t["beta"])),flush=True)
    return dict(info=info,component=rows,pair=together)


def main():
    g.prepare()
    old=g.result("grain_serum")
    v=a.inputs()
    out={k:assess(v,k,old[k],DRAWS) for k in ("classes","molecules")}
    g.write(__file__,dict(results=out,draws=DRAWS,seed=SEED),["grain_serum"])


if __name__=="__main__":
    main()
