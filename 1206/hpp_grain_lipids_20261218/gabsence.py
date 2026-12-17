"""Post-screen selection checks for the first and second regression.

The same survey and stool are observed even in people whose serum analyte
is unavailable. Compare a from the paired subset to a from all reporters.
The expanded products assume the fitted outcome relationship can be carried
to those reporters. They do not identify a missing-not-at-random mechanism.
"""
import gbase as g
import gserum as a
import gmed as med
from gbase import p,check
import numpy as np
from scipy.special import expit


def fit(c,x,y,weight=None):
    if weight is not None:
        w=np.sqrt(weight)
        c,x,y=c*w[:,None],x*w[:,None],y*w.reshape((-1,)+(1,)*(y.ndim-1))
    q=p.orthogonal(c)
    xx=x-q@(q.T@x)
    b,_,rank,_=np.linalg.lstsq(xx,y-q@(q.T@y),rcond=1.e-10)
    if rank!=x.shape[1]:
        raise np.linalg.LinAlgError("unsupported bootstrap")
    return b


def fractions(c,x,m,y,binary):
    # All estimates use marker and X scales learned over all reporters.
    # Use observed Y1 as the denominator even in the baseline-adjusted fit.
    use=np.isfinite(y).all(1)
    any1=np.isfinite(y[:,1])
    if min(x.std(),m.std(0).min(),y[use,1].std())<1.e-10:
        return
    z=a.exposure(x,binary)[:,None]
    v=p.io.dosage(m)
    out=p.zscore(y[any1,1])
    sd=y[any1,1].std(ddof=1)
    d=np.c_[z,v]
    r=y[use]/sd
    adj=np.c_[c[use],r[:,0]]
    try:
        afull=fit(c,z,v)[0]
        acc=fit(c[use],z[use],v[use])[0]
        a1=fit(c[any1],z[any1],v[any1])[0]
        b1=fit(c[any1],d[any1],out)[1:]
        bc=fit(adj,d[use],r[:,1])[1:]
        diff=fit(c[use],d[use],r[:,1]-r[:,0])[1:]
    except np.linalg.LinAlgError:
        return
    return np.stack([afull,acc,acc-afull,a1,bc,b1,acc*bc,afull*bc,a1*b1,afull*b1,afull*diff])


LABEL=["all_a","paired_a","gap_a","later_a","bc","b1","paired","expanded","later","all_later","change"]


def sample(c,x,m,y,h,n,seed):
    boot=[]
    rng=np.random.default_rng(seed)
    ids=med.si.resampler(h)
    binary=np.unique(x).size==2
    point=fractions(c,x,m,y,binary)
    for _ in range(n):
        i=ids(rng)
        v=fractions(c[i],x[i],m[i],y[i],binary)
        if v is not None:
            boot.append(v)
    check(len(boot)>=.98*n,"supported draws")
    lo,hi=np.quantile(boot,[.025,.975],axis=0)
    rows={}
    for i,k in enumerate(LABEL):
        rows[k]={key:dict(beta=float(point[i,j]),ci=[float(lo[i,j]),float(hi[i,j])])
                 for j,key in enumerate(g.SPECIES)}
    return dict(valid=len(boot),summary=rows)


def propensity(z,ok,h):
    # Deterministic family folds. Ridge-logistic response model, .05 penalty.
    total=h.max()+1
    fold=np.random.default_rng(18942).permutation(total)[h]%5
    prob=np.zeros(len(z))
    for j in range(5):
        tr=fold!=j
        v=(z-z[tr].mean(0))/np.maximum(z[tr].std(0),1.e-6)
        v=np.c_[np.ones(len(z)),np.clip(v,-5.,5.)]
        w=v[tr]
        b=np.zeros(w.shape[1])
        penalty=np.r_[0.,np.full(len(b)-1,len(w)*.05)]
        for _ in range(40):
            u=expit(w@b)
            score=w.T@(ok[tr]-u)-penalty*b
            hess=w.T@(w*(u*(1-u))[:,None])+np.diag(penalty+1.e-7)
            step=np.linalg.solve(hess,score)
            b+=step
            if np.max(np.abs(step))<=1.e-7:
                break
        prob[~tr]=expit(v[~tr]@b)
    return np.clip(prob,.1,1.)


def weighted(c,x,m,y,h,coverage):
    z=a.exposure(x,np.unique(x).size==2)[:,None]
    v=p.io.dosage(m)
    ok=np.isfinite(y).all(1)
    prob=propensity(np.c_[c,z,v,coverage],ok.astype(float),h)
    w=1/prob[ok]
    r=y[ok]/y[np.isfinite(y[:,1]),1].std(ddof=1)
    a0=fit(c,z,v)[0]
    a1=fit(c[ok],z[ok],v[ok],w)[0]
    b=fit(np.c_[c[ok],r[:,0]],np.c_[z,v][ok],r[:,1],w)[1:]
    return dict(ess=float(w.sum()**2/(w@w)),max=float(w.max()),a=a1.tolist(),b=b.tolist(),
                ab=(a1*b).tolist(),expanded=(a0*b).tolist())
