"""Separate food amount, diary frequency and fiber content in named products.

For each nested split hold the residual parent and all other fiber sources
fixed. Include zero days. The energy-conditional slope contrasts fiber at
equal energy from this product; a narrow residual range signals weak support.
"""
import gbase as g
import gfiner as d
import gfood as f
import glabels as l
import gresample as r
from gbase import p,check,PID,DAY
import numpy as np
import pandas as pd

CASES=("flat.pita","flat.white","roll.bun","roll.white","other_bread.white","other_bread.dense3",
       "whole_loaf.whole","whole_form.pita","pasta.spaghetti","bulgur.couscous","cereal_other.dense2",
       "flat","roll","other_bread","light","whole_loaf","rye","pasta","rice","bulgur",
       "cereal_other","granola","oats")


def portions(t,days,ev):
    x=l.build(t,days,ev)[0]
    a=f.grain_rows(ev,days)
    lab,z=d.derive(a)
    a["portion"]=10*a.kcal/(a.energy_kcal*a.n)
    a["freq"]=1./a.n
    out={}
    for key in CASES:
        name,_,term=key.partition(".")
        sel=lab.eq(name)
        if term:
            sel&=z[term]
        group=a.loc[sel]
        w=group.groupby(PID)[["value","portion"]].sum()
        w["freq"]=group.loc[group.kcal.gt(0)].drop_duplicates(DAY).groupby(PID).freq.sum()
        q=w.reindex(t.index).fillna(0.).to_numpy(float)
        if not term:
            check(np.allclose(q[:,0],x[:,l.NAMES.index(name)+1]),"same parent")
        check(np.all(q[:,2]<=1.+1.e-9),"days as fraction")
        out[key]=q
    return x,out


def slope(c,h,v,y):
    q=p.orthogonal(c)
    z=v-q@(q.T@v)
    if v.std()<1.e-10 or z.std()<1.e-5*v.std() or np.max(z**2)/(z@z)>.95:
        return
    row=dict(residual=float(z.std()/v.std()))
    for name,m in zip(g.SPECIES,y.T):
        b,u,loo=r.delete(c,v[:,None],m,h)
        est=p.st.interval(b[0],u[:,0])
        est.update(standard=float(b[0]*v.std(ddof=1)),leave=[float(loo.min()),float(loo.max())])
        row[name]=est
    return row


def panel(c,h,x,data,y,prior=None):
    out={}
    for key,d0 in data.items():
        v,k,freq=d0.T
        name,sep,_=key.partition(".")
        j=l.NAMES.index(name)+1
        rest=x[:,j]-v
        ok=np.abs(v)>1.e-9
        if ok.sum()<30 or (sep and (np.abs(rest)>1.e-9).sum()<30):
            continue
        others=np.c_[c,np.delete(x,j,axis=1)]
        if sep:
            others=np.c_[others,rest]
        if prior is not None:
            others=np.c_[others,prior[key]]
        w=np.quantile(np.abs(v[ok]),.95)
        use=np.abs(v)<=w
        tests={"fiber":slope(others,h,v,y),
               "fixed_energy":slope(np.c_[others,k],h,v,y),
               "frequency":slope(others,h,freq,y),
               "energy":slope(others,h,k,y),
               "trim":slope(others[use],p.groups(h[use]),v[use],y[use])}
        out[key]=dict(n=int(ok.sum()),sd=float(v.std(ddof=1)),mean=float(v.mean()),
                      cutoff=float(w),results={k:t for k,t in tests.items() if t})
    return out
