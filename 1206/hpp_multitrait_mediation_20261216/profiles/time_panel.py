"""Negative-time and forward-time comparisons using paired routine blood tests.

All three analytes must be observed together on a valid date in each window.
No use of a serum lipidomics measurement as a future response. Confirmatory
claims are inappropriate because both evaluation panels have been reused.
    python -B profiles/time_panel.py
"""
from pathlib import Path
import os
import sweep as s
import attenuation as a
import numpy as np
import pandas as pd

from inventory import WORK, PID, FAM, check, sha, write
from phenotypes import distinct, read_clinical
from paths import adjusted, clipped, grouped, many, orthogonal, zscore
from scores import confounders

OUT=WORK/"time_panel"
ANALYTES=["tg","hdl","glu"]
OUTCOMES=(*ANALYTES,"tg_over_hdl")
X=("upf","fiber")
STAGES=("past","future","forward","reverse","average","change")
SETTINGS=("all_days","closest","clinical")


def pairs(d,daily,closest=False):
    """Joint measurement on the same day. Equal weight for days within each person."""
    check(d.index.is_unique and not daily.duplicated([PID,"date"]).any(),"duplicate keys")
    valid=daily[ANALYTES].gt(0).all(1)&np.isfinite(daily[ANALYTES]).all(1)
    w=daily.loc[valid].copy()
    w[ANALYTES]=np.log(w[ANALYTES])
    w["tg_over_hdl"]=w.tg-w.hdl
    before=(w[PID].map(d["first"])-w.date).dt.days
    after=(w.date-w[PID].map(d.gut_date)).dt.days
    early,late=before.between(1,730),after.between(90,1095)
    check(not (early&late).any(),"window overlap")
    parts=[]
    for tag,mask,day in [("past",early,before),("future",late,after)]:
        t=w.loc[mask].assign(lag=day.loc[mask]).sort_values("lag")
        g=t.groupby(PID,observed=True)
        u=g[list(OUTCOMES)].first() if closest else g[list(OUTCOMES)].mean()
        u["count"]=g.size()
        u["lag"]=g.lag.min()
        check(np.allclose(u.tg-u.hdl,u.tg_over_hdl),"log ratio")
        parts.append(u.add_prefix(tag+"_"))
    return pd.concat(parts,axis=1,join="inner").reindex(d.index).dropna()


def clocks(t,name):
    """Pre/post clipping is fixed across models. No re-clipping of the differences."""
    v=clipped(t[["past_"+name,"future_"+name]].to_numpy(float))
    a,b=v.T
    y=np.column_stack([a,b,b,a,.5*(a+b),b-a])
    return zscore(y),y.std(0,ddof=1)


def fit(c,x,m,y,g,sc):
    """Signed standardized coefficients and cluster influences for all six clocks."""
    q=orthogonal(c)
    out=[]
    for i,k in enumerate(STAGES):
        z=q
        if k in ("forward","reverse"):
            idx=0 if k=="forward" else 1
            z=orthogonal(np.column_stack([c,y[:,idx]]))
        v=np.column_stack([x,m,y[:,i]])
        pt,inf=a.associations(z,v)
        ref=many(z,x,m,y[:,i],g)
        check(abs(pt[2,0]-ref["ab"][0])<1.e-9,"independent replay")
        adj=np.sqrt((len(x)-1)/(len(x)-z.shape[1]-2))
        out.append((pt[:,0],inf[2,:,0]*adj,float(ref["joint"][0])))
    raw=np.array([v[-1] for v,_,_ in out])*sc
    check(np.isclose(raw[5],raw[1]-raw[0]) and np.isclose(raw[4],.5*(raw[1]+raw[0])),
          "unstandardized differences")
    return out


def effect(t,seed):
    g,groups=pd.factorize(t[FAM])
    check(len(groups)>=100 and t.role.isin(s.EVAL).all(),"held-out families")
    c=np.column_stack([confounders(t,np.ones(len(t),bool)),t.holdout])
    rows,derivs={},[]
    for name in OUTCOMES:
        y,sc=clocks(t,name)
        for x in X:
            xx,mm=zscore(clipped(t[[x,"gut_"+x]].to_numpy(float))).T
            for setting in SETTINGS:
                cov=c
                if setting=="closest":
                    y0,sc0=clocks(t,"nearest_"+name)
                else:
                    y0,sc0=y,sc
                if setting=="clinical":
                    cov=np.column_stack([c,clipped(t[s.BODY].to_numpy(float)),t[s.MED].to_numpy(float)])
                z=fit(cov,xx,mm,y0,g,sc0)
                for stage,(pt,u,p) in zip(STAGES,z,strict=True):
                    rows[(name,x,setting,stage)]=dict(a=float(pt[0]),b=float(pt[1]),ab=float(pt[2]),p=p)
                    derivs.append(u)
    uf=grouped(np.column_stack(derivs),g,len(groups))*np.sqrt(len(groups)/(len(groups)-1))
    sd,crit=a.intervals(uf,seed,quantile=.95)
    holm=adjusted([v["p"] for v in rows.values()])
    for (_,v),sig,h in zip(rows.items(),sd,holm,strict=True):
        v.update(holm=float(h),ci=[float(v["ab"]+i*1.96*sig) for i in (-1,1)],
                 simultaneous=[float(v["ab"]+i*crit*sig) for i in (-1,1)])
    return dict(tests=len(rows),critical=crit,n=len(t),families=len(groups),
                support={k:int(v) for k,v in t.role.value_counts().items()},
                timing={z:t[z].quantile([.1,.5,.9]).tolist() for z in
                        ["past_count","future_count","past_lag","future_lag"]},
                records=[dict(outcome=k[0],x=k[1],model=k[2],clock=k[3],**r) for k,r in rows.items()])


def data():
    d=s.joined()
    d=d.loc[d.role.isin(s.EVAL)&d["last"].lt(d.gut_date)]
    source,cols=read_clinical(d,"blood")
    check(set(ANALYTES)<=set(cols),"blood assays")
    z=distinct(source.dropna(subset=["date"]),[PID,"date"],ANALYTES).reset_index()
    p=pairs(d,z)
    q=pairs(d,z,closest=True)
    check(p.index.equals(q.index),"calendar support")
    for k in ["past","future"]:
        check(p[k+"_count"].equals(q[k+"_count"]),"test counts")
    q.columns=[name.replace("_","_nearest_",1) for name in q]
    t=d.loc[p.index].join(p).join(q)
    u=t.dropna(subset=[*s.BODY,*s.MED,*X,"gut_fiber","gut_upf"])
    return u,len(t)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=s.check_dirs()
    d,total=data()
    out=effect(d,326701)
    print("TEMPORAL",total,out["n"],out["families"],out["support"],out["timing"])
    print("SET",out["tests"],out["critical"])
    for model in SETTINGS:
        for x in X:
            for name in OUTCOMES:
                r=[v for v in out["records"] if (v["x"],v["model"],v["outcome"])==(x,model,name)]
                print("%-9s %-6s %-12s"%(model,x,name),
                      " ".join("%+.4f"%v["ab"] for v in r),"H%.5f"%min(v["holm"] for v in r))
    hits=[v for v in out["records"] if v["holm"]<.05]
    print("PASS",len(hits),[(v["outcome"],v["x"],v["model"],v["clock"]) for v in hits])
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),sweep=parent,pairs=total,results=out))
    print("TIMING VERIFIED",sha(dest))


if __name__=="__main__":
    main()
