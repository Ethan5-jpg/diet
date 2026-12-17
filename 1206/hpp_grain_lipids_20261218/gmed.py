"""Parallel indirect products with post-report baseline lipid L.

All contrasts are one unit: +1 SD in log(1+weekly intake) around the mean,
or indicator 0 to 1. A linear model for L, a joint conditional mean for
the two taxa and an additive outcome imply the identities checked here.
The combined path through each taxon allows X -> L -> M. The conditional
path omits that route. For X*M, report the analogous indirect contrast at
each X setting. These are statistical estimates, dependent on no unmeasured
confounding, comparability, positivity and model assumptions for causal use.
"""
import gbase as g
import gserum as a
import gfocal as f
from gbase import p,check
import serum_intervals as si
import numpy as np

TARGETS={**f.CASES,"oat":("oatmeal","tag_54:1"),"totalfa":("bread","fa"),
         "oatclass":("oatmeal","tag"),"wholeclass":("whole","tag"),
         "wholelyso":("whole","lysopc"),"pe":("bread","pe")}


def paths(c,x,m,y,binary):
    if x.std()<=1.e-10 or np.min(m.std(0))<=1.e-10 or y[:,1].std()<=1.e-10:
        return None
    x=a.exposure(x,binary)
    m=p.io.dosage(m)
    y=p.scaled(y)
    q=p.orthogonal(c)
    mat=np.c_[x,y,m,m*x[:,None]]
    z=mat-q@(q.T@mat)
    # Columns after partialling out C: X,L,Y,M_E,M_B,X*M_E,X*M_B.
    v=z[:,[0,1,3,4,5,6]]
    def fit(x,y):
        b,_,r,_=np.linalg.lstsq(x,y,rcond=1.e-10)
        if r!=x.shape[1]:
            raise np.linalg.LinAlgError("singular resample")
        return b
    try:
        al,total,*am=fit(v[:,[0]],z[:,1:5])[0]
        ac,lm=fit(v[:,:2],z[:,3:5])
        direct,prior,*b=fit(v[:,:4],z[:,2])
        by=fit(v[:,[0,2,3]],z[:,[1,2]])[1:,:]
        coef=fit(v,z[:,2])
    except np.linalg.LinAlgError:
        return None
    am,b=np.asarray(am),np.asarray(b)
    check(np.allclose(am,ac+al*lm,atol=1.e-7) and np.allclose(by[:,1],b+prior*by[:,0]),"sequential paths")
    check(abs(total-direct-al*prior-am@b)<1.e-7,"total path")
    low,high=(x.min(),x.max()) if binary else (-.5,.5)
    ans=dict(total=total,direct=direct,initial=al,persistence=prior,initial_only=al*prior)
    for key,row in dict(a=am,b=b,ab=am*b,conditional=ac*b,sequential=al*lm*b,
                        earlier=am*by[:,0],follow=am*by[:,1],delta=am*(by[:,1]-by[:,0]),
                        interaction=coef[4:],index=am*coef[4:],at_low=am*(coef[2:4]+low*coef[4:]),
                        at_high=am*(coef[2:4]+high*coef[4:])).items():
        for j,z0 in zip(("E","B","sum","difference"),[*row,row.sum(),row[0]-row[1]]):
            ans[j+"."+key]=float(z0)
    return ans


def bootstrap(c,x,m,y,h,seed,draws):
    point=paths(c,x,m,y,np.unique(x).size==2)
    check(point is not None,"full sample")
    binary=np.unique(x).size==2
    rng=np.random.default_rng(seed)
    indices=si.resampler(h)
    boot=[]
    for j in range(draws):
        i=indices(rng)
        v=paths(c[i],x[i],m[i],y[i],binary)
        if v is not None:
            boot.append(list(v.values()))
    check(len(boot)>=.98*draws,"bootstrap support")
    lo,hi=np.quantile(boot,[.025,.975],axis=0)
    rows={k:dict(beta=float(v),ci=[float(l),float(r)]) for (k,v),l,r in zip(point.items(),lo,hi)}
    return dict(n=len(h),nf=int(h.max()+1),draws=draws,valid=len(boot),results=rows)


def arrays(v,k,lipid):
    source="classes" if lipid in v["classes"] else "molecules"
    y=v[source][lipid]
    x=v["x"][k].to_numpy(float)
    ok=np.isfinite(x)&np.isfinite(y).all(1)
    return source,ok,(v["c"][ok],x[ok],v["logs"][ok],y[ok],p.groups(v["family"][ok]))


def contrast(t):
    return g.show(t["beta"],*t["ci"])
