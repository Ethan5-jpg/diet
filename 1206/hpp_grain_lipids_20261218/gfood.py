"""Food dictionary audit. Examine only fixed common descriptors, never export names."""
import gbase as g
import numpy as np
import pandas as pd
from inventory import DAY,PID,read,date,check

TERMS={
    "whole":r"\b(?:whole[ -]?(?:wheat|grain|meal|rye|spelt)s?|whole)\b",
    "multi":r"\b(?:multi[ -]?grain|[57] grains?|seeded|grains)\b",
    "white":r"\b(?:white|plain)\b","rye":r"\brye\b","spelt":r"\bspelt\b",
    "sour":r"\bsour[ -]?dough\b","light":r"\b(?:light|lite|low[ -]?calorie)\b",
    "pita":r"\b(?:pitt?as?|flat[ -]?breads?|laff?a|tortillas?|wraps?|naan)\b",
    "crisp":r"\b(?:crackers?|[a-z]*crisp[ -]?breads?|rusks?|rice cakes?|rice wafers?)\b",
    "roll":r"\b(?:rolls?|buns?|bagels?|baguettes?|ciabatta|challa[h]?)\b",
    "bread":r"\bbreads?\b","bran":r"\bbran\b","oat":r"\b(?:oats?|oatmeal|porridge|quaker)\b",
    "granola":r"\b(?:granola|m[ue]+sli)\b","flake":r"\b(?:corn[ -]?)?flakes?\b",
    "rice":r"\b(?:rice|risotto|basmati)\b","pasta":r"\b(?:pasta|spaghetti|macaroni|noodles?|penne|fusilli|ravioli|lasagn[ae]|orzo)\b",
    "bulgur":r"\b(?:cous[ -]?cous|bulg[uh]r|burghul|burgul|tabbou?leh|freekeh)\b",
    "quinoa":r"\bquinoa\b","buckwheat":r"\bbuckwheat\b","barley":r"\bbarley\b",
    "legume":r"\b(?:beans?|lentils?|peas?|chick[ -]?peas?|hummus)\b",
    "potato":r"\bpotato(?:es)?\b","corn":r"\b(?:corn|maize|polenta)\b",
    "mixed":r"\b(?:sandwich(?:es)?|pizza|salad|soup|chicken|beef|cheese|vegetables?|meat)\b",
}


def clean(s):
    return (s.astype("string").fillna("").str.normalize("NFKD")
            .str.replace(r"[\u0300-\u036f]","",regex=True).str.lower().str.strip())


def read_events(t,days):
    cols=["food_category","short_food_name","product_name","qc_primary_eligible",
          "calories_kcal_clean","dietary_fiber_g_clean"]
    a=read(g.rec.EVENT,DAY+cols,t)
    a["date"]=date(a.date)
    ev=a.loc[a.qc_primary_eligible].merge(days[DAY],on=DAY,validate="many_to_one")
    ev=ev.rename(columns={"calories_kcal_clean":"kcal","dietary_fiber_g_clean":"fiber"})
    ev["category"]=ev.food_category.astype("string").str.strip().fillna("unassigned")
    sums=ev.groupby(DAY)[["kcal","fiber"]].sum().reindex(days.set_index(DAY).index)
    check(np.allclose(sums,days[["energy_kcal","fiber_g"]]),"all diary events")
    other={"Vegetables":"veg","Fruits":"fruit","Pulses and products":"nuts","Nuts, seeds, and products":"nuts"}
    ev["group"]=ev.category.map({**other,**{v:k for k,v in g.OFFICIAL.items()}}).fillna("other")
    return ev


def grain_rows(ev,days):
    a=ev.loc[ev.group.isin(g.OFFICIAL)].copy()
    ref=days[DAY+["energy_kcal"]].copy()
    ref["n"]=ref.groupby(PID).date.transform("size")
    a=a.merge(ref,on=DAY,validate="many_to_one")
    a["value"]=1000.*a.fiber/(a.energy_kcal*a.n)
    full,short=clean(a.product_name),clean(a.short_food_name)
    a["full"]=full.mask(full.eq(""),short)
    a["short"]=short.mask(short.eq(""),full)
    return a


def matches(s):
    keys=pd.Series(s.unique()).astype("string")
    out=pd.DataFrame({k:keys.str.contains(r,regex=True,na=False).to_numpy(bool)
                      for k,r in TERMS.items()},index=keys)
    z=out.loc[s].copy()
    z.index=s.index
    return z


def profile(a,col,n):
    rows={}
    u=matches(a[col])
    u["blank"]=a[col].eq("").to_numpy(bool)
    u["latin"]=a[col].str.contains("[a-z]",regex=True).to_numpy(bool)
    u["none"]=~u[list(TERMS)].any(axis=1)
    for key,v in a.loc[a.value.gt(0)].groupby("group"):
        if v[PID].nunique()<10:
            continue
        info={}
        for name,mask in u.loc[v.index].items():
            w=v.loc[mask]
            m=w[PID].nunique()
            if m>=10:
                info[name]=[int(m),round(100*float(w.value.sum()/v.value.sum()),2)]
        rows[str(key)]=dict(n=int(v[PID].nunique()),density=float(v.value.sum()/n),terms=info)
    return rows
