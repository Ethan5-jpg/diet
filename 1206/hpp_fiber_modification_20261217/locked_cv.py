"""Locked-main-effect prediction checks in whole families.

The received diet and microbiome directions were learned outside each
evaluation family. Train every other projection and transformation inside
the training folds. The additive comparator includes the SAME axes, PCs,
nonlinear main effects, and host-by-fiber terms. The main prediction stays
fixed. Project interaction candidates off the protected main space, then
fit ridged corrections on the training residual. Do not select a winner.
Treat family-resampled prediction differences as descriptive uncertainty
conditional on the out-of-fold predictions, not unconditional CV tests.
"""
from dataclasses import dataclass
import study_io as io
import numpy as np
from scipy.linalg import eigh
from inventory import check
from scores import EPS

SEEDS=(78137,80537,34319,65239)
FOLDS=5
DRAWS=3999
MODELS=("score","three","shannon","legacy","gut_pc","all","curved","half","reliable")
PC=8


@dataclass
class Data:
    label:str
    g:np.ndarray
    host:np.ndarray  # first columns age, sex, BMI
    diet_gut:np.ndarray  # fiber, marker, Shannon, three
    ab:np.ndarray
    outcomes:dict  # untransformed or logged; tuple (response, extra baseline controls)
    days:np.ndarray=None

    def __post_init__(self):
        n=len(self.g)
        check(self.diet_gut.shape==(n,4) and self.host.shape[1]>=3,"feature dimensions")
        check(np.array_equal(np.unique(self.g),np.arange(self.g.max()+1)),"family labels")
        for y,c in self.outcomes.values():
            check(y.shape==(n,) and c.ndim==2 and all(len(v)==n and np.isfinite(v).all()
                  for v in (self.host,self.ab,self.diet_gut,c,y)),"complete rows")
        check(self.days is None or (len(self.days)==n and np.all(self.days>0)),"diary days")


def scale(v,tr,winsor=True):
    a=v.astype(float)
    if winsor and a.shape[1]:
        a=np.clip(a,*np.quantile(a[tr],[.01,.99],axis=0))
    std=a[tr].std(0)
    return (a-a[tr].mean(0))/np.where(std>1.e-9,std,1.)


def pcs(ab,tr,dim=PC):
    sel=(ab[tr]>0).mean(0)>=.10
    a=np.log(ab[:,sel]+EPS)
    a=scale(a-a.mean(1)[:,None],tr,False)
    v=a[tr]
    n,p=v.shape
    check(min(n,p)>dim,"taxon support")
    if p<=n:
        _,r=eigh(v.T@v,subset_by_index=(p-dim,p-1))
    else:
        w,u=eigh(v@v.T,subset_by_index=(n-dim,n-1))
        check(w[0]>1.e-8,"PC support")
        r=v.T@u/np.sqrt(w)
    return scale(a@r[:,::-1],tr)


def folds(g,seed):
    nf=int(g.max())+1
    check(nf>=FOLDS*5,"enough families")
    order=np.random.default_rng(seed).permutation(nf)
    fold=np.empty(nf,int)
    fold[order]=np.arange(nf)%FOLDS
    return fold[g]


def lock(a,train):
    h=scale(a.host,train)
    x,m,z,p=scale(a.diet_gut,train).T
    pc=pcs(a.ab,train)
    host=np.column_stack([h,h[:,0]**2,h[:,0]*h[:,1],h[:,2]**2,x[:,None]*h[:,:3]])
    base=np.column_stack([host,x,x*x,m,z,p,m*m,z*z,p*p,pc])
    legacy=np.c_[z,p]
    low=np.c_[m,z,p]
    linear=np.c_[low,pc[:,:3]]
    all_axes=np.c_[low,pc]
    blocks=dict(score=m[:,None],three=p[:,None],shannon=z[:,None],legacy=legacy,gut_pc=pc,
                all=all_axes,curved=np.c_[linear,low**2,x[:,None]*linear])
    terms={k:x[:,None]*v for k,v in blocks.items()}
    return base,terms


def solve(v,y,tr,penalty):
    xx=v[tr].T@v[tr]
    return np.linalg.solve(xx+np.eye(len(xx))*tr.sum()*penalty,v[tr].T@y[tr])


def predict(a,train,base,terms,y,prior):
    test=~train
    c=scale(np.column_stack([base,prior]),train,False)
    mu=y[train].mean()
    beta=solve(c,y-mu,train,.01)
    fitted=mu+c@beta
    e=y-fitted
    # Use the training span. Exclude unstable singular vectors from
    # protection in nearly collinear designs (e.g., rare lifestyle levels).
    proj=np.c_[np.ones(len(y)),c]
    pinv=np.linalg.pinv(proj[train],rcond=1.e-6)
    add={}
    for name,v in terms.items():
        r=v-proj@(pinv@v[train])
        r=scale(r,train,False)
        correction=r[test]@solve(r,e,train,.35)
        add[name]=correction
    add["half"]=.5*add["all"]
    reliability=1. if a.days is None else np.minimum(1.,np.sqrt(a.days[test]/6.))
    add["reliable"]=reliability*.5*(add["legacy"]+add["gut_pc"])
    return np.column_stack([fitted[test]]+[fitted[test]+add[k] for k in MODELS])


def loss(y,pred):
    # positive difference = lower residual sum of squares than common benchmark
    e2=(y[:,None]-pred)**2
    return e2[:,0],e2[:,0:1]-e2[:,1:]


def summarize(y,g,cost,gain,by_fold):
    n=len(y)
    denom=((y-y.mean())**2).sum()
    r2=1-cost.sum(axis=1)/denom
    lifts=100*gain.sum(axis=1)/denom
    avg=gain.mean(0)
    inside=cost.mean(axis=0)
    check(np.all(np.isfinite(lifts)),"finite out-of-fold scores")
    nf=int(g.max())+1
    acc=np.zeros((nf,len(MODELS)+3))
    yy=y-y.mean()
    np.add.at(acc,g,np.c_[np.ones(n),yy,yy*yy,avg])
    rng=np.random.default_rng(243095)
    blocks=[]
    for j in range(0,DRAWS,256):
        w=rng.multinomial(nf,np.full(nf,1./nf),size=min(256,DRAWS-j))@acc
        ss=w[:,2]-w[:,1]**2/w[:,0]
        blocks.append(100*w[:,3:]/ss[:,None])
    ci=np.quantile(np.vstack(blocks),[.025,.975],axis=0)
    rows={}
    for i,name in enumerate(MODELS):
        rows[name]=dict(pp=float(lifts[:,i].mean()),ci=ci[:,i].tolist(),
                        splits=lifts[:,i].tolist(),positive=int((by_fold[:,i]>0).sum()),
                        relative_error=float(avg[:,i].sum()/inside.sum()))
    return dict(n=n,nf=nf,base_r2=float(r2.mean()),base_splits=r2.tolist(),rows=rows)


def evaluate(a):
    result={}
    for label,(y,extra) in a.outcomes.items():
        result[label]=[[],[],[]]
    for seed in SEEDS:
        f=folds(a.g,seed)
        preds={k:np.full((len(f),len(MODELS)+1),np.nan) for k in result}
        for j in range(FOLDS):
            train=f!=j
            check(not set(a.g[train])&set(a.g[~train]),"whole families")
            base,blocks=lock(a,train)
            for k,(y,extra) in a.outcomes.items():
                p=predict(a,train,base,blocks,y,extra)
                preds[k][~train]=p
                result[k][2].append(loss(y[~train],p)[1].sum(0))
        for k,p in preds.items():
            cost,gain=loss(a.outcomes[k][0],p)
            result[k][0].append(cost)
            result[k][1].append(gain)
    return {k:summarize(a.outcomes[k][0],a.g,*map(np.array,x)) for k,x in result.items()}
