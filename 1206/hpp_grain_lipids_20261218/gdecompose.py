"""Attribution of a calibrated score to survey responses.

The covariance shares sum to one. To decompose the fitted interaction
coefficient, residualize its outcome on all other model terms. Multiply
the residual by each predictor block times the taxon. Use the denominator
of the full residualized product for every block. Components may have
opposite signs. These are descriptive decompositions, not causal shares.
"""
import gbase as g
import gproxy as z
import gserum as a
import gfocal as f
from gbase import p,check
import numpy as np


def ridge(src,y,q):
    fill=np.nanmedian(src,axis=0)
    t=np.where(np.isfinite(src),src,fill)
    r=np.where(np.isfinite(q),q,fill)
    lo,hi=np.quantile(t,[.01,.99],axis=0)
    hi=np.where(lo==hi,t.max(0),hi)
    t,r=np.clip(t,lo,hi),np.clip(r,lo,hi)
    mid,sd=t.mean(0),np.maximum(t.std(0),1.e-8)
    t,r=(t-mid)/sd,(r-mid)/sd
    k=np.linalg.solve(t.T@t+len(t)*.1*np.eye(t.shape[1]),t.T@(y-y.mean(0)))
    pred=r[:,:,None]*k[None,:,:]
    check(np.allclose(pred.sum(1)+y.mean(0),z.predict(src,y,q)),"exact ridge")
    return pred


def group_indices(names):
    def bucket(k):
        if k in ("bread","cereal"):
            return k
        if k.startswith("bread"):
            return "bread_type"
        if k.startswith("cereal"):
            label=k.replace("_","")
            if label in ("cereal1","cereal3","cereal4"):
                return {"cereal1":"flakes","cereal3":"oatmeal","cereal4":"granola"}[label]
            return "other_cereal"
        return "fruit_veg"
    tags=np.array([bucket(k) for k in names])
    check(len(set(tags))==8,"response blocks")
    return {key:tags==key for key in sorted(set(tags))}


def decompose(c,m,y,terms,taxon,blocks):
    centered=terms-terms.mean(0)
    score=centered.sum(1)
    x=p.io.dosage(score)
    denom=p.clipped(score).std(ddof=1)
    groups={k:centered[:,w].sum(1)/denom for k,w in blocks.items()}
    groups["clipping"]=x-sum(groups.values())
    q=p.orthogonal(np.c_[c,x,m,x*m[:,1-taxon]])
    t=x*m[:,taxon]
    residual=t-q@(q.T@t)
    proj=(y-q@(q.T@y))*m[:,taxon]/(residual@residual)
    rows={k:dict(share=float(x@v/(x@x)),part=float(proj@v)) for k,v in groups.items()}
    check(np.isclose(sum(v["share"] for v in rows.values()),1.),"score decomposition")
    return rows


def alternative(c,m,h,y,x,binary=False,adjust=None):
    ok=np.isfinite(x)
    if adjust is not None:
        ok&=np.isfinite(adjust)
    if not a.eligible(x[ok],binary) or np.count_nonzero(x[ok])<10:
        return
    q=a.exposure(x[ok],binary)
    w=p.io.dosage(m[ok])
    low,high=p.scaled(y[ok]).T
    z0=np.c_[c[ok],low]
    if adjust is not None:
        b=p.io.dosage(adjust[ok])
        z0=np.c_[z0,b,b[:,None]*w]
    design=np.c_[q,w,q[:,None]*w]
    if np.linalg.matrix_rank(np.c_[z0,design])!=np.linalg.matrix_rank(z0)+5:
        return
    return f.fit(z0,q,w,p.groups(h[ok]),high)
