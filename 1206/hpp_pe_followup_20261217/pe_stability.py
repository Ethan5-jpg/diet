"""Location, asymmetry and matched diary agreement after a new change report.

Estimate group differences in individual changes, not differences between
cross-sectional medians. Respect family membership for all deleted fits and
uncertainty intervals. Day-level observations stay inside their own visits.
"""
import pe_core as p
import pe_expanded as ex
import pe_reported as rep
import pe_cooked as ck
import serum_refit as bootstrap
import numpy as np
from inventory import FAM,check
from scipy.stats import spearmanr

DRAWS=4999
SEED=515628
KEYS=("density","veg","plant4","grams")
NAMES=("mean","median","trim","magnitude")


def location(q):
    # A 20% trimmed mean removes floor(0.2 * n) at each tail.
    k=len(q)//5
    return np.stack([q.mean(0),np.median(q,axis=0),np.sort(q,axis=0)[k:len(q)-k].mean(0),
                     np.abs(q).mean(0)])


def analyze(a,b,d,g):
    ix=np.arange(len(d))
    def one(i):
        u=b[i]-a[i]
        ctrl=location(u[d[i]==0])
        test=location(u[d[i]==1])
        return np.stack([ctrl,test,test-ctrl])
    observed=one(ix)
    deleted=np.stack([one(ix[g!=j]) for j in range(g.max()+1)])
    rng=np.random.default_rng(SEED)
    sims=[]
    for _ in range(DRAWS):
        ids,=bootstrap.indices([g],rng)
        if min(np.bincount(d[ids].astype(int),minlength=2))>=2:
            sims.append(one(ids))
    check(len(sims)>.995*DRAWS,"bootstrap support")
    lo,hi=np.quantile(sims,[.025,.975],axis=0)
    z=deleted[:,2,0]
    beta=observed[2,0]
    out=dict(n=len(d),nf=int(g.max()+1),positive=int(d.sum()),successful=len(sims),
             method=list(NAMES),estimate=observed.tolist(),interval=[lo.tolist(),hi.tolist()],
             same_sign=(z*beta>0).mean(0).tolist(),
             influence=(np.max(np.abs(z-beta),axis=0)/np.maximum(abs(beta),1.e-10)).tolist())
    return out


def association(q0,q1,a,b,s):
    u=ck.codes(q0)
    w=ck.codes(q1)
    out={}
    for col in (ck.COOK,ck.RAW):
        x=w[col]-u[col]
        y=(b.veg-a.veg).to_numpy(float)
        sel=s&np.isfinite(x+y)
        if sel.sum()<25:
            continue
        i=x[sel]
        j=y[sel]
        out[col]=dict(n=len(i),corr=float(np.corrcoef(i,j)[0,1]),
                     rank=float(spearmanr(i,j).statistic))
    return out


def main():
    p.prepare()
    reference=p.result("pe_reported")
    h,q0,q1,p0,p1=ex.pool()
    flags=ex.subsets(q0,q1,p0,p1)
    a,b=ex.foods(h,flags["repeated"],[p0,p1])
    take=flags["new"].to_numpy()
    d=q1.loc[take,rep.COL].ne(0).to_numpy(float)
    g=p.groups(h.loc[take,FAM])
    cols=list(KEYS)
    r=analyze(a.loc[take,cols].to_numpy(float),b.loc[take,cols].to_numpy(float),d,g)
    print("REPORT",r["n"],r["nf"],r["positive"],r["successful"])
    for j,k in enumerate(KEYS):
        check(np.isclose(r["estimate"][2][0][j],reference["new"][k]["difference"]["beta"]),
              "paired difference")
        print("DELETE",k,p.nums(r["same_sign"][j],r["influence"][j]))
        for i,label in enumerate(NAMES):
            print(k,label,p.nums(*[v[i][j] for v in r["estimate"]],
                *[w[2][i][j] for w in r["interval"]]))
    agree={k:association(q0,q1,a,b,flags[k].to_numpy()) for k in ("new","repeated")}
    for k,v in agree.items():
        print("MATCH",k,v)
    p.write(__file__,dict(report=r,agreement=agree,keys=KEYS,seed=SEED,draws=DRAWS),["pe_reported"])


if __name__=="__main__":
    main()
