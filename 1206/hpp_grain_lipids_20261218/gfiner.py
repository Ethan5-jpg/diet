"""One nested diary split at a time with the other food sources fixed.

The nutrient cutpoints are descriptive thresholds in g per 100 kcal.
A fiber-dense product is not necessarily whole grain. Assign all nutrients
of a recorded event to its descriptor, not to inferred ingredients.
"""
import gbase as g
import gfood as f
import glabels as l
import gsplit as s
import gresample as r
from gbase import p,PID,check
import numpy as np
import pandas as pd

SPLITS={
    "flat":("pita","wrap","white","mixed"),
    "roll":("bun","bagel","baguette","challah","white","mixed"),
    "other_bread":("white","sour","mixed","sandwich","multi","dense3"),
    "whole_loaf":("whole","spelt","light","sour","multi","dense3"),
    "whole_form":("pita","crisp","bun"),
    "rye":("whole","light"),
    "pasta":("noodle","spaghetti","mixed"),
    "rice":("brown","mixed"),
    "potato":("sweet",),
    "bulgur":("couscous",),
    "cereal_other":("fiber_cereal","flakes","cream","dense2","dense3","dense4"),
    "granola":("oats","cream","dense2"),
    "oats":("oats","dense3")
}
RULES={"pita":r"\bpitt?as?\b","wrap":r"\b(?:tortillas?|wraps?|laff?a|naan)\b",
       "bun":r"\b(?:rolls?|buns?)\b","bagel":r"\bbagels?\b",
       "baguette":r"\b(?:baguettes?|ciabatta)\b","challah":r"\bchalla[h]?\b",
       "noodle":r"\bnoodles?\b","spaghetti":r"\bspaghetti\b",
       "couscous":r"\bcous[ -]?cous\b"}
THRESHOLD=30


def derive(a):
    labels,z=l.assign(a)
    for name,pattern in RULES.items():
        z[name]=a.full.str.contains(pattern,na=False).to_numpy(bool)
    for cut in (2,3,4):
        z["dense"+str(cut)]=a.kcal.gt(0)&(100*a.fiber>=cut*a.kcal)
    return labels,z


def detail(t,days,ev):
    x=l.build(t,days,ev)[0]
    a=f.grain_rows(ev,days)
    labels,z=derive(a)
    parts={}
    for key,names in SPLITS.items():
        sub=labels.eq(key)
        i=l.NAMES.index(key)+1
        full=a.loc[sub].groupby(PID).value.sum().reindex(t.index,fill_value=0)
        check(np.allclose(full,x[:,i]),"event weights")
        for k in names:
            part=a.loc[sub&z[k]].groupby(PID).value.sum().reindex(t.index,fill_value=0)
            parts[key+"."+k]=part.to_numpy(float)
    return x,parts


def estimate(c,gid,x,m,parts,prior=None):
    rows={}
    for label,v in parts.items():
        key=label.split(".")[0]
        j=l.NAMES.index(key)+1
        rest=x[:,j]-v
        n=int((np.abs(v)>1.e-9).sum())
        other=int((np.abs(rest)>1.e-9).sum())
        if min(n,other)<THRESHOLD:
            continue
        ref=np.delete(x,[0,j],axis=1)
        ctl=np.c_[c,ref]
        if prior is not None:
            # Adjust for the same subtype in the initial diary.
            ctl=np.c_[ctl,prior[label]]
        d=np.c_[x[:,0],v,rest]
        out={}
        for code,y in zip(g.SPECIES,m.T):
            b,u,loo=r.delete(ctl,d,y,gid)
            eq={}
            for k,axis in dict(veg=[-1.,1.,0.],other=[-1.,0.,1.],diff=[0.,1.,-1.],add=[0.,1.,0.]).items():
                row=p.st.interval(b@axis,u@axis)
                row.update(leave=[float((loo@axis).min()),float((loo@axis).max())])
                eq[k]=row
            out[code]=eq
        rows[label]=dict(n=n,other=other,mean=float(v.mean()),parent=float(x[:,j].mean()),est=out)
    return rows
