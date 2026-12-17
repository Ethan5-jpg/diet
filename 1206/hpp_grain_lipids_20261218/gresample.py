"""Cluster deletion and restricted-null score multipliers, with synchronized families.

The sign procedure holds null scores fixed. It is a sensitivity analysis
with approximate cluster symmetry, not an exact permutation of exposures.
"""
import gbase as g
from gbase import p,check
import numpy as np


def delete(c,x,y,h):
    # Sherman-Morrison-Woodbury deletion of one household. If an indicator
    # for a nuisance category disappears, explicitly refit its reduced span.
    a=np.c_[p.orthogonal(c),x]
    k=x.shape[1]
    z=np.linalg.pinv(a,rcond=1.e-10)
    b=z@y
    e=y-a@b
    hmax=int(h.max()+1)
    groups=np.bincount(h)
    inv=np.argsort(h,kind="stable")
    theta=b[-k:]
    den=1-np.einsum("ij,ji->i",a,z)
    loo=np.zeros((hmax,k))
    fast=(groups[h]==1)&(den>1.e-7)
    loo[h[fast]]=theta-z[-k:,fast].T*(e[fast]/den[fast])[:,None]
    for label in np.unique(h[~fast]):
        take=h==label
        mat=np.eye(int(take.sum()))-a[take]@z[:,take]
        if np.linalg.eigvalsh(mat).min()>1.e-7:
            loo[label]=theta-z[-k:,take]@np.linalg.solve(mat,e[take])
        else:
            q=p.orthogonal(c[~take])
            v=x[~take]-q@(q.T@x[~take])
            w=y[~take]-q@(q.T@y[~take])
            check(np.linalg.matrix_rank(v)==k,"unidentifiable family deletion")
            loo[label]=np.linalg.lstsq(v,w,rcond=1.e-10)[0]
    u=(loo-loo.mean(0))*np.sqrt((hmax-1)/hmax)
    check(np.isfinite(u).all() and len(inv)==len(y),"influence")
    return theta,u,loo


def restricted(c,x,y,h):
    q=p.orthogonal(c)
    w=np.linalg.pinv(x-q@(q.T@x),rcond=1.e-10)
    e=y-q@(q.T@y)
    scores=np.column_stack([np.bincount(h,weights=v*e) for v in w])
    if x.shape[1]==1:
        return scores/np.linalg.norm(scores)
    check(np.linalg.matrix_rank(scores)==x.shape[1],"null support")
    return np.linalg.qr(scores,mode="reduced")[0]


def single_and_joint(c,x,y,h):
    one=np.column_stack([restricted(np.c_[c,np.delete(x,j,axis=1)],x[:,[j]],y,h)
                         for j in range(x.shape[1])])
    return one,restricted(c,x,y,h)


def signs(scores,seed,draws,dim):
    # Rows correspond to the same households, including zero contributions
    # for households without the analyte or exposure in a given model.
    check(scores.shape[1]%dim==0,"matched dimensions")
    rng=np.random.default_rng(seed)
    target=np.sum(scores.sum(0).reshape(-1,dim)**2,axis=1)
    raw=np.zeros(len(target))
    high=raw.copy()
    for j in range(0,draws,384):
        size=min(384,draws-j)
        v=2.*rng.integers(2,size=(size,len(scores)),dtype=np.int8)-1.
        a=v@scores
        w=(a*a).reshape(size,-1,dim).sum(2)
        raw+=np.count_nonzero(w>=target-1.e-12,axis=0)
        high+=np.count_nonzero(w.max(axis=1)[:,None]>=target-1.e-12,axis=0)
    return (raw+1)/(draws+1),(high+1)/(draws+1)
