"""Can an apparent agreement of two interaction columns survive leverage checks?

Use diaries solely as measurement-validation labels. Compare raw, trimmed,
ranked and residualized products. Reassign the shared triad in equal-size
household blocks as a benchmark, retaining each person's paired changes.
This is a sensitivity benchmark, not an exchangeability claim for markers.
"""
import study_io as io
import trajectory as tj
import after_stool as a
import panels as pa
import serum_cohort as co
import numpy as np
import pandas as pd
from inventory import FAM,check
from scipy.stats import rankdata
from paths import orthogonal

SEED=311249
DRAWS=9999


def corr(x,y):
    u=x-x.mean(0)
    v=y-y.mean(0)
    return (u*v).sum(0)/np.sqrt((u*u).sum(0)*(v*v).sum(0))


def diagnose(x,y,g):
    r=float(corr(x,y))
    leave=np.array([corr(x[g!=i],y[g!=i]) for i in np.unique(g)])
    u=x-x.mean()
    v=y-y.mean()
    parts=np.bincount(g,weights=u*v)
    share=np.abs(parts)/np.abs(parts).sum()
    count=np.bincount(g)
    w=np.column_stack([count,*[np.bincount(g,weights=val) for val in (u,v,u*u,v*v,u*v)]])
    rng=np.random.default_rng(SEED)
    boot=[]
    for i in range(0,DRAWS,500):
        idx=rng.integers(len(w),size=(min(DRAWS-i,500),len(w)))
        n,px,py,xx,yy,xy=w[idx].sum(1).T
        boot.extend((xy-px*py/n)/np.sqrt((xx-px**2/n)*(yy-py**2/n)))
    check(np.isfinite(boot).all(),"bootstrap correlations")
    return dict(r=r,lo=float(leave.min()),hi=float(leave.max()),ci=np.quantile(boot,[.025,.975]).tolist(),
                share=float(share.max()),effective=float(1/(share@share)))


def reassign(x,y,z,g):
    rng=np.random.default_rng(SEED)
    sizes=np.bincount(g)
    clusters=[np.stack([np.flatnonzero(g==k) for k in np.flatnonzero(sizes==size)])
              for size in np.unique(sizes)]
    goal=abs(corr(x*z,y*z))
    vals=[]
    for i in range(0,DRAWS,250):
        n=min(250,DRAWS-i)
        marker=np.empty((len(g),n))
        for block in clusters:
            order=rng.random((len(block),n)).argsort(axis=0)
            marker[block.ravel()]=z[block[order].transpose(0,2,1).reshape(-1,n)]
        vals.extend(corr(x[:,None]*marker,y[:,None]*marker))
    p=float((1+(np.abs(vals)>=goal-1.e-12).sum())/(DRAWS+1))
    return dict(fraction=p,range=np.quantile(vals,[.025,.5,.975]).tolist())


def compare(x,y,z,m,n,g,c):
    def residual(u,v):
        q=orthogonal(np.c_[c,u,v,z,v*z])
        w=u*z
        return w-q@(q.T@w)
    def rank(v):
        r=rankdata(v)
        return r-r.mean()
    def clip(v):
        return np.clip(v,*np.quantile(v,[.05,.95]))
    out={}
    for key,u,v in (("unweighted",x,y),("product",x*z,y*z),
                    ("winsor_product",clip(x*z),clip(y*z)),
                    ("winsor_input",clip(x)*clip(z),clip(y)*clip(z)),
                    ("ranks",rank(x*z),rank(y*z)),("rank_marker",x*rank(z),y*rank(z)),
                    ("residual",residual(x,m),residual(y,n))):
        out[key]=diagnose(u,v,g)
    return out,reassign(x,y,z,g)


def main():
    io.preflight()
    source=io.result("paired_diet")["agreements"]["original"]
    t,z,_,_=tj.roster()
    d=a.ex.diary(t,co.FIRST)
    valid=d["last"].lt(t.gut_date)&t.fiber2.notna()
    x=t.x2-t.x1
    y=t.fiber2-d.fiber
    v=t.loc[valid]
    x=(x-x.mean()).loc[valid].to_numpy(float)
    y=(y.loc[valid]-y.loc[valid].mean()).to_numpy(float)
    m=((v.x1+v.x2)*.5).to_numpy(float)
    n=((d.fiber.loc[valid]+v.fiber2)*.5).to_numpy(float)
    g,units=pd.factorize(v[FAM])
    h=io.dosage(t.three.to_numpy(float))[valid]
    c=np.c_[pa.sf.covariates(v),(v.y1-v.q2).dt.days/30]
    rows,benchmark=compare(x,y,h,m,n,g,c)
    z0=h-h.mean()
    rows["centered_subsample"]=diagnose((x-x.mean())*z0,y*z0,g)
    check(np.isclose(rows["product"]["r"],source["product"]["r"]),"raw agreement")
    print("PAIRS",len(g),len(units),benchmark)
    for k,r in rows.items():
        print(k,*[round(v,6) for v in (r["r"],*r["ci"],r["lo"],r["hi"],r["share"],r["effective"])])
    io.save(__file__,dict(n=len(g),nf=len(units),seed=SEED,draws=DRAWS,rows=rows,benchmark=benchmark),
            ["trajectory.py","after_stool.py","panels.py","interaction_stats.py","dxa_timing.py",
             "schedule_check.py"],["paired_diet"])


if __name__=="__main__":
    main()
