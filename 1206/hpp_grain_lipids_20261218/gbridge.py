"""Common-question bridge across disjoint families, on common assay units.

Each exposure has an identical definition and scaling in the two panels.
Fit the first equation in families with reports validated against diaries.
Fit the outcome equation only where subsequent serum was measured. The
marginal first equations can differ across panels. This is a transport
sensitivity analysis, not identification of a causal effect.
"""
import gbase as g
import gserum as a
import gresample as r
import gproxy as z
import gmed as med
from gbase import p,check
import numpy as np
import pandas as pd

TYPES={"bread":("white","brown","whole","other"),"cereal":("flakes","oatmeal","granola")}
CASES={"pce":("bread","pce_38:5"),"behenic":("bread","fa_22:0_behenic_acid"),
       "whole":("whole","tag_52:7"),"oat":("oatmeal","tag_54:1"),
       "pc":("flakes","pc_40:8"),"coq":("flakes","coenzyme_q10"),
       "granola":("granola","ps")}


def donor(target):
    t,q,h,c,observed=z.donor()
    ab,idx=p.pa.sf.stool(t,target["taxa"])
    check(idx.equals(t.index) and not set(t[g.FAM])&set(target["family"]),"household holdout")
    return dict(x=a.reports(q),family=t[g.FAM].to_numpy(),c=c,logs=g.logeb(ab,target["taxa"]))


def design(key):
    return next([k,*v] for k,v in TYPES.items() if key in (k,*v))


def common(t,s,continuous):
    # Mean and SD are fixed on target complete pairs for a given endpoint.
    # Apply those same bounds to the unrelated first-stage panel.
    y,v=t.copy(),s.copy()
    if np.any(continuous):
        q=t[:,continuous]
        lo,hi=np.quantile(q,[.01,.99],axis=0)
        w=np.clip(q,lo,hi)
        scale=w.std(0,ddof=1)
        check((scale>0).all(),"common units")
        y[:,continuous]=w/scale
        v[:,continuous]=np.clip(s[:,continuous],lo,hi)/scale
    center=y.mean(0)
    return y-center,v-center


def first(c,x,m,h,robust):
    coefs=[]
    errors=[]
    for col in m.T:
        b,u,*_=(r.delete(c,x,col,h) if robust else p.st.fit(c,x,col,h))
        coefs.append(b)
        errors.append(u)
    return np.array(coefs).T,np.stack(errors,axis=2)


def eq(target,source,y,labels):
    def array(v):
        return np.c_[v["x"][labels].to_numpy(float),v["logs"]]
    t,s=array(target),array(source)
    t0=np.isfinite(t).all(1)&np.isfinite(y).all(1)
    s0=np.isfinite(s).all(1)
    known=[t0,s0]
    flag=np.array([name in a.QUANTITY for name in labels]+[True,True])
    values=common(t[t0],s[s0],flag)
    x,m=values[0][:,:-2],values[0][:,-2:]
    firsts=[]
    for j,v in enumerate([target,source]):
        ok=known[j]
        data=values[j]
        h=p.groups(v["family"][ok])
        firsts.append(first(v["c"][ok],data[:,:-2],data[:,-2:],h,j==0))
    prior,resp=p.scaled(y[t0]).T
    h=p.groups(target["family"][t0])
    cov=np.c_[target["c"][t0],prior,x]
    b,u,_=r.delete(cov,m,resp,h)
    mod,ui,_=r.delete(np.c_[cov,m],np.c_[x*m[:,0,None],x*m[:,1,None]],resp,h)
    return firsts,b,u,mod,ui,int(t0.sum()),int(s0.sum())


def product(a1,a2,coef,se,seed):
    # Independent panels. Draw from the joint robust normal approximation,
    # preserving cross-taxon covariance within both equations.
    h,k=a1
    w,q=a2
    rng=np.random.default_rng(seed)
    def sample(mean,inf):
        return rng.multivariate_normal(mean,inf.T@inf,size=49999,check_valid="raise")
    draws=sample(w,q)*sample(coef,se)
    ans={}
    for name,d in zip((*g.SPECIES,"sum","difference"),np.array([[1.,0.],[0.,1.],[1.,1.],[1.,-1.]])):
        v=(w*coef)@d
        info=dict(value=float(v),ci=np.quantile(draws@d,[.025,.975]).tolist(),
                  paired=float((h*coef)@d))
        if name in g.SPECIES:
            j=g.SPECIES.index(name)
            a0=p.st.interval(h[j],k[:,j])
            aext=p.st.interval(w[j],q[:,j])
            b=p.st.interval(coef[j],se[:,j])
            gap=p.st.interval(h[j]-w[j],np.r_[k[:,j],-q[:,j]])
            info.update(a=a0,external=aext,b=b,heterogeneity=gap,p=max(aext["p"],b["p"]))
        ans[name]=info
    return ans


def contrast(out,weights,seed):
    firsts,b,u,mod,ui,nt,ns=out
    w=np.asarray(weights)
    estimates=[(w@z,np.einsum("njk,j->nk",inf,w)) for z,inf in firsts]
    j=len(w)
    inter=np.array([w@mod[:j],w@mod[j:]])
    iv=np.c_[ui[:,:j]@w,ui[:,j:]@w]
    return dict(n=nt,donors=ns,indirect=product(*estimates,b,u,seed),
                index=product(*estimates,inter,iv,seed+1))
