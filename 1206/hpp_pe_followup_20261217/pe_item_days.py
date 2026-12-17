"""Re-sample families and diary days under two hot-item coding rules.

On the common sample, fit both standardized measures with all lower order
terms, and contrast movement in tandem with disagreement. Disagreement is
between different instruments years apart, not an observed intake change.
"""
import pe_core as p
import pe_cooked as ck
import pe_vegetable as veg
import pe_preparation as prep
import pe_paths as paths
import pe_stats as st
import serum_refit as boot
import numpy as np
import pandas as pd
from inventory import DAY,PID,check

SEED=423111
DRAWS=1999


def inputs(r):
    days=veg.daily(r.t,p.co.AWAY)
    mask=veg.means(r.t,days).days.ge(3).to_numpy()
    t=r.t.loc[mask]
    q=days.loc[days[PID].isin(t.index)]
    a=prep.events(t,q)
    labels=[prep.tag(a,k)=="hot" for k in ("full","union")]
    agree=~t.index.isin(a.loc[labels[0]!=labels[1],PID])
    tab=pd.DataFrame(index=q.set_index(DAY).index)
    for j,sel in enumerate(labels):
        check(a.loc[sel].weight_g.between(0,2400).all(),"mass")
        values=a.loc[sel].groupby(DAY).weight_g.sum()
        tab[j]=values.reindex(tab.index,fill_value=0.)
    d={k:v.to_numpy(float) for k,v in tab.groupby(level=PID)}
    log=[d[i] for i in t.index]
    survey=np.log1p(ck.codes(t)[ck.COOK])
    ab=r.raw[r.sel][mask]
    z=np.log1p(np.c_[ab.sum(1),ab[:,2]]/.0001)
    check(len(t)==84 and agree.sum()==73 and np.isfinite(survey).sum()==79,"paired support")
    return log,agree,survey,z,r.c[mask],r.d[mask],r.y[mask],p.groups(r.g[mask])


def terms(x,d,z):
    return np.c_[x,x*d,x*z,x*z*d]


def coefficients(v):
    return paths.solve(v[:,:-1],v[:,-1])


def estimate(c,d,y,z,foods,matched):
    # Residualize once, then take individual and joint coefficients.
    z=p.io.dosage(z)
    x=p.io.dosage(foods)
    q=p.orthogonal(np.c_[c,d,z,d*z])
    a=np.column_stack([*(terms(f,d,z) for f in x.T),y])
    a-=q@(q.T@a)
    names=["full","union","form"][:x.shape[1]]
    out={}
    for j,name in enumerate(names):
        v=a[:,4*j:4*j+4]
        out[name]=float(coefficients(np.c_[v,a[:,-1]])[-1])
        if matched and name!="form":
            b=coefficients(np.c_[v,a[:,-5:]])
            # Mean=(form+diary)/2, discrepancy=diary-form.
            out[name+"_common"]=float(b[3]+b[7])
            out[name+"_difference"]=float((b[3]-b[7])/2)
    if "union" in out:
        out["rule"]=out["union"]-out["full"]
    return out


def run(args,rng=None,day=False):
    log,agree,survey,z,c,d,y,g=args
    ix,=boot.indices([g],rng)
    if day:
        u=np.stack([log[i][rng.integers(0,len(log[i]),len(log[i]))].mean(0) for i in ix])
    else:
        u=np.stack([log[i].mean(0) for i in ix])
    ans={}
    for k,sel in (("all",np.ones(len(ix),bool)),("same",agree[ix]),("paired",np.isfinite(survey[ix]))):
        i=ix[sel]
        m=d[i]
        b=p.scaled(y[i])
        x=u[sel]
        if k=="same":
            check(np.allclose(x[:,0],x[:,1]),"coding")
            x=x[:,:1]
        if k=="paired":
            x=np.c_[x,survey[i]]
        for phase in ("change","conditioned"):
            a=p.precov(c[i],m,b,phase)
            response=p.series(b)[phase]
            for j,name in enumerate(("triad","rectale")):
                result=estimate(a,m,response,z[i,j],x,k=="paired")
                ans.update({".".join([k,phase,name,l]):v for l,v in result.items()})
    return ans


def main():
    p.prepare()
    ref=p.result("pe_sensitivity")
    p.result("pe_day_boot")
    args=inputs(p.cohort())
    obs=run(args)
    for tag,key in (("all.change.triad.full","main"),("all.change.triad.union","union"),
                    ("same.change.triad.full","agreement")):
        check(np.isclose(obs[tag],ref["rows"][key+".change.main"]["beta"]),"same sample")
    print("GRID",len(obs),flush=True)
    keys=list(obs)
    samples={k:np.empty((DRAWS,len(keys))) for k in ("family","nested")}
    for i in range(DRAWS):
        for k in samples:
            rng=np.random.default_rng(np.random.SeedSequence([SEED,i]))
            v=run(args,rng,k=="nested")
            samples[k][i]=[v[key] for key in keys]
        if (i+1)%400==0:
            print("DRAW",i+1,flush=True)
    out={k:st.summarize(v,np.array(list(obs.values())),keys) for k,v in samples.items()}
    for k,v in out["family"].items():
        h=out["nested"][k]
        print("DIARY",k,p.nums(v["beta"],*v["ci"],*h["ci"],*v["sim"],*h["sim"]))
    p.write(__file__,dict(rows=out,draws=DRAWS,seed=SEED),["pe_sensitivity","pe_day_boot"])


if __name__=="__main__":
    main()
