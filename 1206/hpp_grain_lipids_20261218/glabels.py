"""Fixed, disjoint descriptor groups within the five original food classes.

All fiber in a food event follows the assigned category. A descriptor does
not measure ingredients, recipe proportions, milling or soluble fiber.
Use alternative priorities and conservative reassignment to check ambiguity.
"""
import gbase as g
import gfood as f
import gsplit as s
import numpy as np
import pandas as pd
from inventory import check,PID

BREAD=("rye","whole_loaf","whole_form","light","flat","roll","crisp","other_bread")
SIDE=("oats","granola","cereal_other","potato","rice","pasta","bulgur",
      "quinoa_buckwheat","other_side")
NAMES=BREAD+SIDE
EXTRA={
    "oats":r"\b(?:oats?|oatmeal|oatflakes?)\b",
    "porridge":r"\b(?:porridge|quaker)\b",
    "bran_cereal":r"\b(?:bran(?:flakes?)?|all[ -]?bran|wheat[ -]?bran)\b",
    "fiber_cereal":r"\b(?:fib(?:er|re)[ -]?(?:1|one|rich|plus)?|psyllium)\b",
    "corn_flakes":r"\b(?:corn[ -]?flakes?|corn|maize)\b",
    "brown":r"\b(?:brown|dark|black)\b",
    "sweet":r"\bsweet[ -]?potato(?:es)?\b",
    "sliced":r"\b(?:slice[ds]?|loaf)\b",
    "sandwich":r"\b(?:sandwich(?:es)?|toast(?:ed)?|pizza)\b",
    "bread_alt":r"\b(?:gluten[ -]?free|buckwheat|corn|rice)\b",
    "grain_pasta":r"\b(?:pasta|spaghetti|noodles?|macaroni|lasagn[ae]|penne)\b",
    "wheat":r"\bwheat\b",
    "cream":r"\b(?:chocolate|honey|sugar|sweetened|cocoa)\b",
    "flakes":r"\b(?:flakes?|branflakes?|cornflakes?)\b",
}


def signals(a,col):
    z=f.matches(a[col])
    keys=pd.Series(a[col].unique()).astype("string")
    out=pd.DataFrame({k:keys.str.contains(r,na=False,regex=True).to_numpy(bool)
                      for k,r in EXTRA.items()},index=keys)
    extra=out.loc[a[col]].copy()
    extra.index=z.index
    return z.join(extra)


def assign(a,col="full",mode="main"):
    # order is part of the definition. For example granola with oats is
    # counted once as granola. Potato is separated from grain products.
    b=a.group.isin(["bread","wholebread"])
    w=a.group.eq("wholebread")
    ce=a.group.eq("cereal")
    z=signals(a,col)
    oat=z.oats|z.porridge
    if mode=="explicit":
        oat=z.oats
        w=z.whole
    form=z.pita|z.crisp|z.roll
    bi=[(z.rye,"rye"),(w&form,"whole_form"),(w,"whole_loaf"),(z.light,"light"),
        (z.crisp,"crisp"),(z.pita,"flat"),(z.roll,"roll")]
    si=[(z.granola,"granola"),(oat,"oats"),(ce,"cereal_other"),(z.potato,"potato"),
        (z.quinoa|z.buckwheat,"quinoa_buckwheat"),(z.bulgur,"bulgur"),(z.pasta,"pasta"),(z.rice,"rice")]
    if mode=="form":
        bi=[(z.rye,"rye"),(w&form,"whole_form"),(z.light,"light"),(w,"whole_loaf"),
            (z.pita,"flat"),(z.roll,"roll"),(z.crisp,"crisp")]
        si[0],si[1]=si[1],si[0]
    if mode=="simple":
        bi.insert(0,(z.mixed,"other_bread"))
        si.insert(0,(z.mixed,"other_side"))
    def apply(rules,default):
        return np.select([i.to_numpy(bool) for i,_ in rules],[j for _,j in rules],default=default)
    v=pd.Series(np.where(b,apply(bi,"other_bread"),apply(si,"other_side")),index=a.index)
    check(v.isin(NAMES).all(),"label vocabulary")
    return v,z


def labels(ev,col="full",mode="main"):
    base=ev.group.copy()
    a=ev.loc[base.isin(g.OFFICIAL)].copy()
    full,short=f.clean(a.product_name),f.clean(a.short_food_name)
    a["full"]=full.mask(full.eq(""),short)
    a["short"]=short.mask(short.eq(""),full)
    h,z=assign(a,col,mode)
    base.loc[a.index]=h
    return base


def build(t,d,ev,col="full",mode="main"):
    return s.matrix(t,d,ev,NAMES,labels(ev,col,mode))


def profiles(t,days,ev):
    a=f.grain_rows(ev,days)
    a=a.loc[a.value.gt(0)].copy()
    a["label"],z=assign(a)
    rows={}
    for name,v in a.groupby("label"):
        if v[PID].nunique()<10:
            continue
        w=float(v.value.sum())
        tags={}
        for k,m in z.loc[v.index].items():
            u=v.loc[m]
            freq=u[PID].nunique()
            if freq>=10:
                tags[k]=dict(n=int(freq),share=float(u.value.sum()/w))
        rows[name]=dict(n=int(v[PID].nunique()),density=w/len(t),tags=tags)
    return rows


def first_eligible(t,q):
    # Count each day once. Exclude visits straddling baseline stool.
    v=q.loc[q.research_stage.eq(g.p.co.FIRST)]
    a=v.groupby(PID).agg(n=("date","size"),lo=("date","min"),hi=("date","max"))
    lag=(t.gut_date.reindex(a.index)-a.lo).dt.days
    ok=(a.n>=3)&((a.hi-a.lo).dt.days<=90)&(a.hi<t.gut_date.reindex(a.index))&lag.le(365)
    return v.loc[v[PID].isin(a.index[ok])].copy()


def design(t,d,when):
    q=d.groupby(PID).agg(n=("date","size"),end=("date","max"),kcal=("energy_kcal","mean"))
    q=q.reindex(t.index)
    yr=(when-pd.Timestamp("2019-01-01")).dt.days/365.25
    age=(t.age_calendar_years-50.)/10.
    sex=t.sex_code
    lag=(when-q.end).dt.days
    check(lag.gt(0).all() and q.n.ge(3).all(),"date order")
    return np.c_[np.ones(len(t)),age,age**2,sex,age*sex,yr,np.cos(2*np.pi*yr),
                 np.sin(2*np.pi*yr),np.log(q.kcal),q.n,np.log1p(lag)].astype(float)
