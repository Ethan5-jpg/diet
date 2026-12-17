"""Split the residual cereal group without inspecting individual product names."""
import gbase as g
import gfood as f
import glabels as l
import gsplit as s
from gbase import p,check,PID
import pandas as pd
import numpy as np

EXTRA=("fiber_label","bran_label","corn_flakes","remaining_cereal")
NAMES=tuple(k for k in l.NAMES if k!="cereal_other")+EXTRA
OTHER=l.NAMES.index("cereal_other")+1


def split(ev,col="full"):
    labels=l.labels(ev,col)
    a=ev.loc[labels.eq("cereal_other")].copy()
    full,short=f.clean(a.product_name),f.clean(a.short_food_name)
    a["full"]=full.mask(full.eq(""),short)
    a["short"]=short.mask(short.eq(""),full)
    z=l.signals(a,col)
    labels.loc[a.index]=np.select([v.to_numpy(bool) for v in
                  (z.fiber_cereal,z.bran_cereal,z.corn_flakes|z.flakes)],EXTRA[:3],default=EXTRA[3])
    return labels


def summarize(t,d,ev):
    a=f.grain_rows(ev,d)
    a["label"]=split(a)
    a=a.loc[a.label.isin(EXTRA)&a.value.gt(0)]
    rows={}
    for name,v in a.groupby("label"):
        val=v.groupby(PID).value.sum()
        if len(val)<10:
            continue
        desc={}
        for k,m in dict(high=v.full.str.contains(r"\b(?:high|rich)\b"),
                        one=v.full.str.contains(r"fib(?:er|re)[ -]?(?:1|one)\b"),
                        plain=v.full.str.contains(r"\b(?:plain|natural)\b"),
                        sweet=v.full.str.contains(r"\b(?:sugar|chocolate|cocoa|honey)\b"),
                        corn=v.full.str.contains(r"\bcorn"),
                        agree=split(v,"short").eq(name)).items():
            w=v.loc[m]
            if w[PID].nunique()>=10:
                desc[k]=float(w.value.sum()/v.value.sum())
        rows[name]=dict(n=len(val),mean=float(val.sum()/len(t)),median=float(val.median()),
                share=float(val.sum()/a.value.sum()),median_g=float(v.fiber.median()),tags=desc)
    return rows


def details(t,d,ev,col="full"):
    a=s.matrix(t,d,ev,NAMES,split(ev,col))[0]
    b=l.build(t,d,ev,col)[0]
    check(np.allclose(a[:,1+len(NAMES)-len(EXTRA):1+len(NAMES)].sum(1),b[:,OTHER]),"cereal reconciliation")
    return b,a


def collapse(a,names=NAMES):
    # Pool rare or absent subtypes to avoid high-leverage estimates.
    idx=[names.index(k)+1 for k in EXTRA]
    selected=[i for i in idx if np.count_nonzero(a[:,i])>=30]
    rest=[i for i in idx if i not in selected]
    if rest and np.count_nonzero(a[:,rest].sum(1))<30:
        check(selected,"no supported cereal contrast")
        j=max(selected,key=lambda j:np.count_nonzero(a[:,j]))
        selected.remove(j)
        rest.append(j)
    labels=[k for k in names if k not in EXTRA]+[names[i-1] for i in selected]
    x=a[:,list(range(idx[0]))+selected]
    if rest:
        labels.append("pooled_cereal")
        x=np.c_[x,a[:,rest].sum(1)]
    x=np.c_[x,a[:,-3:]]
    check(np.allclose(x.sum(1),a.sum(1)),"collapsed totals")
    return x,tuple(labels)


def leave(c,x,y,h,w):
    a=np.c_[p.orthogonal(c),x]
    z=np.linalg.pinv(a,rcond=1.e-10)
    b=z@y
    res=y-a@b
    u=w@z[-len(w):]
    point=float(w@b[-len(w):])
    out=point-u*res/np.maximum(1-np.einsum("ij,ji->i",a,z),1.e-12)
    count=np.bincount(h)
    vals=list(out[count[h]==1])
    for k in np.flatnonzero(count>1):
        i=h==k
        step=np.linalg.solve(np.eye(i.sum())-a[i]@z[:,i],res[i])
        vals.append(point-u[i]@step)
    check(len(vals)==len(count),"cluster deletions")
    return [float(min(vals)),float(max(vals))]


def effects(c,gid,x,y,names):
    b,u,w,_,_=p.st.fit(c,x,y,gid)
    rows={}
    eye=np.eye(x.shape[1])
    weights=x[:,1:-3].mean(0)
    # A comparison with the observed mix of other grains, with weights
    # re-normalized after removing the focal component. For change analyses
    # this reference is deliberately not used.
    for i,k in enumerate(names,1):
        if k not in (*EXTRA,"pooled_cereal","cereal_other","oats","granola","pasta","flat","roll","rice","rye","other_bread"):
            continue
        r={}
        contrasts=dict(veg=eye[i]-eye[0],additional=eye[i],other=eye[i]-eye[-1])
        if np.min(weights)>=0:
            mix=weights.copy()
            mix[i-1]=0
            contrasts["grain"]=eye[i]-mix@eye[1:-3]/mix.sum()
        for name,a in contrasts.items():
            r[name]=p.st.interval(b@a,u@a)
        w0=contrasts["veg"]@w
        r["max_weight"]=float(np.abs(w0).max()/np.linalg.norm(w0))
        r["leave"]=leave(c,x,y,gid,contrasts["veg"])
        rows[k]=r
    return rows
