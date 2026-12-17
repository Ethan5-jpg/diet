"""Candidate-specific interaction diagnostics on the stored serum scale.

All cross-validation estimates are post-selection. Restricting ranges is
a support diagnostic and does not create a separate validation panel.
"""
from itertools import combinations
import gbase as g
import gserum as a
import gresample as r
from gbase import p,check
import numpy as np


def leave_pairs(c,x,m,h,y):
    # Exact deletion of all pairs of households. Only aggregated bounds
    # leave this function. If nuisance categories disappear, refit their span.
    terms=x[:,None]*m
    z=np.c_[p.orthogonal(np.c_[c,x,m]),terms]
    w=np.linalg.pinv(z,rcond=1.e-10)
    b=w@y
    e=y-z@b
    groups=[np.flatnonzero(h==j) for j in range(int(h.max())+1)]
    support=np.array([len(i) for i in groups])
    hat=z@w
    out=[]
    for j,k in combinations(range(len(groups)),2):
        idx=np.r_[groups[j],groups[k]]
        d=np.eye(len(idx))-hat[np.ix_(idx,idx)]
        if np.linalg.eigvalsh(d).min()<1.e-7:
            keep=(h!=j)&(h!=k)
            q=p.orthogonal(z[keep,:-2])
            t=terms[keep]-q@(q.T@terms[keep])
            check(np.linalg.matrix_rank(t)==2,"two-family estimability")
            coef=np.linalg.lstsq(t,y[keep]-q@(q.T@y[keep]),rcond=1.e-10)[0]
        else:
            coef=b[-2:]-w[-2:,idx]@np.linalg.solve(d,e[idx])
        out.append(coef)
    check(support.sum()==len(y),"family support")
    return dict(n=len(out),low=np.min(out,0).tolist(),high=np.max(out,0).tolist())


def held(c,x,m,h,y,binary):
    # The target is the observed later intensity. No target clipping.
    # Exposure and abundance clipping bounds are derived from training rows.
    errors=np.zeros((len(x),4))
    for i in range(int(h.max()+1)):
        train=h!=i
        u=m if binary else np.c_[m,x]
        v=p.clipped(u,training=train)
        z=(v-v[train].mean(0))/v[train].std(0)
        w=x-x[train].mean() if binary else z[:,2]
        mm=z[:,:2]
        base=np.c_[c,w,mm]
        designs=(base,np.c_[base,w*mm[:,0]],np.c_[base,w*mm[:,1]],np.c_[base,w[:,None]*mm])
        for j,d in enumerate(designs):
            coef=np.linalg.lstsq(d[train],y[train],rcond=1.e-10)[0]
            errors[~train,j]=y[~train]-d[~train]@coef
    loss=errors**2
    out={}
    for j,k in enumerate(("E","B","both"),1):
        d=loss[:,0]-loss[:,j]
        sums=np.bincount(h,weights=d)
        out[k]=dict(gain=float(1-loss[:,j].sum()/loss[:,0].sum()),
                    mae_gain=float(1-np.abs(errors[:,j]).sum()/np.abs(errors[:,0]).sum()),
                    improved=int((sums>0).sum()),nf=int(len(sums)))
    return out


def support(c,x,m,h,y,binary):
    # Keep a common scale when comparing restrictions.
    masks={"all":np.ones(len(h),bool),"above_min":m[:,0]>np.min(m[:,0])}
    for q in (.025,.05,.10):
        lo,hi=np.quantile(m[:,0],[q,1.-q])
        masks["inside"+str(q)]=(m[:,0]>=lo)&(m[:,0]<=hi)
        if binary:
            cuts=np.array([np.quantile(m[x==k,0],[q,1.-q]) for k in np.unique(x)])
            masks["overlap"+str(q)]=(m[:,0]>=cuts[:,0].max())&(m[:,0]<=cuts[:,1].min())
    out={}
    for tag,mask in masks.items():
        if mask.sum()<52 or (binary and min(np.sum(x[mask]>0),np.sum(x[mask]<0))<10):
            continue
        t=x[mask]
        fam=p.groups(h[mask])
        w=m[mask]
        terms=np.c_[t,w,t[:,None]*w]
        b,u,loo=r.delete(c[mask],terms,y[mask],fam)
        row=dict(n=int(mask.sum()),beta=p.st.interval(b[3],u[:,3]),
                 limits=np.quantile(w[:,0],[.1,.9]).tolist())
        if binary:
            row["positive"]=int((t>0).sum())
            for label,d in [("yes",t.max()),("no",t.min())]:
                row[label]=p.st.interval(b[1]+b[3]*d,u[:,1]+u[:,3]*d)
        out[tag]=row
    return out


def joint_times(c,x,m0,m1,h,y):
    a,b=np.c_[m0,x[:,None]*m0],np.c_[m1,x[:,None]*m1]
    beta,u,_=r.delete(np.c_[c,x],np.c_[a,b],y,h)
    out={}
    for i,k in enumerate(g.SPECIES):
        v=i+2
        out[k]=dict(early=p.st.interval(beta[v],u[:,v]),late=p.st.interval(beta[v+4],u[:,v+4]),
             change=p.st.interval(beta[v+4]-beta[v],u[:,v+4]-u[:,v]),
             stable=p.st.interval(beta[v+4]+beta[v],u[:,v+4]+u[:,v]),
             rho=float(np.corrcoef(m0[:,i],m1[:,i])[0,1]))
    return out
