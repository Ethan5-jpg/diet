"""Descriptive decompositions of the fitted mean, on one additive scale.

For X from -0.5 to +0.5 and reference gut score M=0, decompose the
model-based contrast into a controlled direct part, reference interaction,
mediated interaction and pure indirect part. The formula follows the
four-way decomposition (https://pmc.ncbi.nlm.nih.gov/articles/PMC4220271/).
No causal identification is asserted. A separate Z model allows the first
and second slopes to vary by a third marker in the same stool specimen.
Neither repeated assessments nor model averaging make Z pre-exposure.
"""
import study_io as io
import numpy as np
from paths import orthogonal
from inventory import check


def partition(a, direct, b, d, low=-.5, high=.5, ref=0., intercept=0.):
    dx = high-low
    m0,m1 = intercept+a*low,intercept+a*high
    cde = (direct+d*ref)*dx
    reference = d*dx*(m0-ref)
    pure = (b+d*low)*(m1-m0)
    both = d*dx*(m1-m0)
    at_high = (b+d*high)*(m1-m0)
    total = direct*dx + b*(m1-m0) + d*(high*m1-low*m0)
    check(abs(pure+both-at_high)<1.e-8 and abs(cde+reference+both+pure-total)<1.e-8,
          "four components")
    return dict(a=a,b=b,product=d,cde=cde,reference=reference,pure=pure,mediated_int=both,
                high=at_high,mid=(pure+at_high)/2,total=total)


def coefficients(x,y):
    vals,_,rank,_ = np.linalg.lstsq(x,y,rcond=1.e-10)
    check(rank==x.shape[1],"distinct regression slopes")
    return vals


def calc(c,v,ys):
    """Columns of v are centered standardized X, M, Shannon and panel score."""
    x,m,h,p = v.T
    check(abs(x.mean())<1.e-7 and abs(m.mean())<1.e-7,"center X and M")
    q = orthogonal(c)
    mat = np.column_stack([x,m,x*m,h,x*h,m*h,p,x*p,m*p,ys])
    r = mat-q@(q.T@mat)
    a = r[:,0]@r[:,1]/(r[:,0]@r[:,0])
    theta = coefficients(r[:,:3],r[:,9:])
    joint = {}
    for j,zname in [(3,"shannon"),(6,"three")]:
        first = coefficients(r[:,[0,j,j+1]],r[:,1])
        # Both X:Z and M:Z are in the outcome model, along with X:M.
        # Average the two indirect contrasts over reference X=-.5 and +.5.
        # M slope at X=0 is then b + bmz * Z.
        second = coefficients(r[:,[0,1,2,j,j+1,j+2]],r[:,9:])
        separate=coefficients(r[:,[0,j,j+1]],r[:,9:])
        joint[zname]=(first,second,separate)
    out=[]
    for i,col in enumerate(theta.T):
        row = partition(a,*col)
        for key,(first,second,separate) in joint.items():
            row[key+"_product"]=separate[-1,i]
            az,bz = first[2],second[5,i]
            a0,b0 = first[0],second[1,i]
            low,high = (a0-az)*(b0-bz),(a0+az)*(b0+bz)
            gap = 2*(az*b0+a0*bz)
            check(abs(high-low-gap)<1.e-8, "moderated indirect contrast")
            for term,val in dict(a0=a0,az=az,b0=b0,bz=bz,low=low,high=high,gap=gap).items():
                row[key+"_"+term]=val
        out.append(row)
    return out


def summary(pt, samples, keys):
    """Percentile intervals plus simultaneous max standardized deviations for keys."""
    check(list(pt)==list(samples[0]) and set(keys)<=set(pt), "bootstrap columns")
    obs = np.array(list(pt.values()))
    vals = np.asarray([list(r.values()) for r in samples])
    check(np.isfinite(vals).all(),"finite replicates")
    sd = vals.std(axis=0,ddof=1)
    mask = np.array([k in keys for k in pt])
    check(sd[mask].min()>1.e-12,"empty family")
    crit = float(np.quantile(np.max(np.abs((vals[:,mask]-obs[mask])/sd[mask]),1),.95))
    limits = np.quantile(vals,[.025,.975],axis=0).T
    rows = {}
    for i,k in enumerate(pt):
        rows[k]=dict(value=float(obs[i]),ci=limits[i].tolist(),positive=int((vals[:,i]>0).sum()))
        if k in keys:
            rows[k]["sim"]=[float(obs[i]+j*crit*sd[i]) for j in (-1,1)]
    return dict(draws=len(samples),planned=len(keys),critical=crit,rows=rows)
