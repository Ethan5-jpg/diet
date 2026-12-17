"""Selected-candidate diagnostics, always label as post-screen."""
import gbase as g
import gserum as a
import gresample as r
from gbase import p,check
import numpy as np
import pandas as pd

CASES={"pcether":("bread","pce_38:5"),"ubiquinone":("flakes","coenzyme_q10"),
       "fatty":("bread","fa_18:1"),"white":("white","tag_50:0"),
       "behenic":("bread","fa_22:0_behenic_acid"),"whole":("whole","tag_52:7")}


def raw(v,key):
    return np.column_stack([w.loc[v["t"].index,"lipid:"+key].to_numpy(float) for w in v["waves"]])


def rank(x):
    return p.zscore(pd.DataFrame(x).rank().to_numpy(float))


def extra(t):
    u=p.ex.predictors(t).iloc[:,:6].to_numpy(float)
    w=np.where(np.isfinite(u),u,np.nanmedian(u,axis=0))
    return p.io.dosage(w)


def clr(v):
    return v["logs"]-np.log1p(v["ab"]/.0001).mean(axis=1,keepdims=True)


def late(v):
    t=v["t"]
    ab,index=p.pa.sf.stool(t,v["taxa"],p.co.AWAY)
    u=pd.DataFrame(g.logeb(ab,v["taxa"]),index=index)
    return u.where(t.loc[index,"gut2_date"].gt(t.loc[index,"y1"]),axis=0).reindex(t.index).to_numpy(float)


def fit(c,x,m,h,y,inter=True):
    # Include a separate interaction for each organism in one regression.
    a=np.c_[x,m,x[:,None]*m] if inter else np.c_[x,m]
    b,u,loo=r.delete(c,a,y,h)
    out={}
    for i,j in enumerate(g.SPECIES):
        k=i+(3 if inter else 1)
        v=p.st.interval(b[k],u[:,k])
        v.update(low=float(loo[:,k].min()),high=float(loo[:,k].max()))
        if inter:
            levels=np.quantile(m[:,i],[.25,.75])
            for key,val in zip(("q25","q75"),levels):
                v[key]=p.st.interval(b[0]+b[k]*val,u[:,0]+val*u[:,k])
        out[j]=v
    out["difference"]=p.st.interval(b[-2]-b[-1],u[:,-2]-u[:,-1])
    out["both"]=p.st.wald(b[-2:],u[:,-2:])
    out["n"]=len(y)
    out["nf"]=int(h.max()+1)
    return out


def candidates(v,key,lipid,post):
    c,x,m,h,y=a.model_input(v,key,v["molecules"][lipid])
    obs=raw(v,lipid)
    ok=np.isfinite(obs).all(1)&v["x"][key].notna().to_numpy()
    basic=v["basic"][ok]
    t=v["t"].loc[ok]
    u=extra(t)
    if key in a.QUANTITY:
        u=np.delete(u,list(p.co.FOODS).index(key),axis=1)
    yr=rank(obs[ok])
    l,f=y.T
    cols=np.c_[c,l]
    md=p.io.dosage(clr(v)[ok])
    mr=rank(v["logs"][ok])
    orig=p.scaled(obs[ok])
    # Strengthen control for main effects and the possibility of moderation
    # by age, sex or the previous serum measurement instead of stool.
    z=np.c_[basic[:,1],basic[:,3],l]
    terms=np.c_[cols,z*x[:,None],z*m[:,0,None],z*m[:,1,None],m**2]
    if key not in a.CHOICES:
        terms=np.c_[terms,x*x]
    for name,r0,xx,mm,yy in [
        ("prior",c,x,m,l),("follow",c,x,m,f),("delta",c,x,m,f-l),("primary",cols,x,m,f),
        ("basic",np.c_[basic,l],x,m,f),("diet",np.c_[cols,u],x,m,f),
        ("bends",terms,x,m,f),("stored",np.c_[c,orig[:,0]],x,m,orig[:,1]),
        ("clr",cols,x,md,f),("rankgut",cols,x,mr,f),("ranklipid",np.c_[c,yr[:,0]],x,m,yr[:,1]),
        ("coverage",np.c_[cols,t.cover0,t.cover1,(t.gut_date-t.question).dt.days,
                                   (t.gut_date-t.y0).dt.days],x,m,f)]:
        yield name,r0,xx,mm,h,yy
    later=post[ok]
    match=np.isfinite(later).all(1)
    for name,keep in [("match",match),("late",match),("no_rx",t.rx_lipids.eq(0).to_numpy()),
                      ("midgap",(t.y1-t.gut_date).dt.days.between(548,913).to_numpy())]:
        if not a.eligible(x[keep]-x.min(),key in a.CHOICES):
            continue
        if key in a.CHOICES and np.unique(x[keep]).size<2:
            continue
        mm=p.io.dosage(later[keep]) if name=="late" else p.io.dosage(v["logs"][ok][keep])
        yield name,cols[keep],x[keep],mm,p.groups(h[keep]),f[keep]


def paired(v,key,lipid):
    a0=raw(v,lipid)
    s=v["x"][key].notna().to_numpy()
    u=np.isfinite(a0)
    return {z:g.count(s&k) for z,k in {"report":s,"y0":u[:,0],"y1":u[:,1],
          "paired":u.all(1),"baseline_only":u[:,0]&~u[:,1],"follow_only":~u[:,0]&u[:,1]}.items()}
