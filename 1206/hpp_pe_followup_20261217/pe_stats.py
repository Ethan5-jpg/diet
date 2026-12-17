"""Household-robust contrasts for a common endpoint and standardized markers."""
import pe_core as p
import numpy as np
from itertools import combinations
from paths import orthogonal
from inventory import check
import interaction_stats as st

SEED=412992
DRAWS=19999


def residual(c,mat):
    q=orthogonal(c)
    return mat-q@(q.T@mat)


def test(c,x,y,g):
    b,u,*_=st.fit(c,x[:,None],y,g)
    return st.interval(b[0],u[:,0]),u[:,0]


def signs(rows,scores,draws=DRAWS,seed=SEED):
    if not rows:
        return
    v=np.column_stack(scores)
    v=v/np.linalg.norm(v,axis=0)
    bound=np.abs(v.sum(0))-1.e-12
    own=np.ones(len(rows))
    maxp=own.copy()
    rng=np.random.default_rng(seed)
    for start in range(0,draws,512):
        w=2.*rng.integers(0,2,size=(min(512,draws-start),len(v)),dtype=np.int8)-1.
        z=np.abs(w@v)
        own+=(z>=bound).sum(0)
        maxp+=(z.max(1)[:,None]>=bound).sum(0)
    for r,a,b in zip(rows,own,maxp,strict=True):
        r.update(sign=float(a/(draws+1)),maxp=float(b/(draws+1)))
    st.correct(rows,"holm")


def design(c,x,d,m):
    m=np.asarray(m).reshape(len(x),-1)
    a=x[:,None]*m
    return np.c_[c,x,d,x*d,m,d[:,None]*m],a,d[:,None]*a


def moderation(c,x,d,m,y,g,names):
    """X,D,marker main terms, all pairwise terms and each X*D*marker."""
    controls,base,gap=design(c,x,d,m)
    k=len(names)
    check(base.shape[1]==k,"axes")
    b,u,w,rank,e=st.fit(controls,np.c_[base,gap],y,g)
    r={"rank":rank,"n":len(x),"nf":int(g.max()+1)}
    scores=[]
    for j,name in enumerate(names):
        h=j+k
        # Residual of each specific three-way term given all other terms.
        v=w[h]/(w[h]@w[h])
        red=e+b[h]*v
        scores.append(np.bincount(g,weights=v*red))
        r[name]={"stable":st.interval(b[j],u[:,j]),"changed":st.interval(b[j]+b[h],u[:,j]+u[:,h]),
                 "gap":st.interval(b[h],u[:,h])}
    r["joint"]=st.wald(b[k:],u[:,k:])
    if k>=2:
        r["contrast"]={names[i]+"-"+names[j]:st.interval(b[k+i]-b[k+j],u[:,k+i]-u[:,k+j])
                       for i,j in combinations(range(k),2)}
        r["equality"]=st.wald(b[k+1:]-b[k],u[:,k+1:]-u[:,[k]])
    return r,u[:,k:],scores


def single(c,x,d,z,y,g):
    r,u,s=moderation(c,x,d,z,y,g,["marker"])
    return r["marker"],u[:,0],s[0]


def compare(a,u,b,v):
    return st.interval(a["beta"]-b["beta"],u-v)


def phase(c,x,d,z,pair,g):
    out={}
    for k,y in p.series(pair).items():
        adj=p.precov(c,d,pair,k)
        out[k]=single(adj,x,d,z,y,g)[0]
    for side in ("stable","changed","gap"):
        check(np.isclose(out["follow"][side]["beta"]-out["prior"][side]["beta"],
                         out["change"][side]["beta"]),"time identity")
    return out


def summarize(values,obs,names):
    """Pointwise percentile and simultaneous maximum standardized intervals."""
    sd=values.std(0,ddof=1)
    check(np.all(np.isfinite(values)) and sd.min()>1.e-12,"varying replicates")
    mult=np.quantile(np.max(np.abs((values-obs)/sd),axis=1),.95)
    return {k:dict(beta=float(a),ci=np.quantile(v,[.025,.975]).tolist(),
                   sim=[float(a-s*mult),float(a+s*mult)])
            for k,a,v,s in zip(names,obs,values.T,sd,strict=True)}
