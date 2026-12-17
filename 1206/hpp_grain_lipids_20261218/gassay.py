"""Expand the time-ordered panel without requiring the earlier profile score.

Identify serum fields using metadata, not name patterns. For extra assays
retain only genuinely observed values and do not train thresholds on outcomes.
"""
import gbase as g
import gserum as a
import gfocal as f
from gbase import p,check
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def fields():
    file=g.raw("lipid").parent/"metadata/serum_lipidomics_data_dictionary.csv"
    d=pd.read_csv(file,dtype=str)
    schema=set(pq.read_schema(g.raw("lipid")).names)
    ok=d.tabular_field_name.isin(schema)&d.units.eq("Intensity (log10)")&d.transformation.eq("log1p")
    out=sorted(d.loc[ok,"tabular_field_name"].unique())
    check(len(out)==187,"instrument dictionary")
    return out


def expanded(v):
    origin,_=p.co.locked()
    order=p.co.clock(origin)
    use=order["ordered"]
    t=p.pa.risk.enrich(origin.loc[use])
    check(t.index.is_unique and v["t"].index.isin(t.index).all(),"ordered cohort")
    miss=t[p.pa.risk.SIZE].isna()
    if miss.any().any():
        t=t.copy()
        t[p.pa.risk.SIZE]=t[p.pa.risk.SIZE].fillna(t[p.pa.risk.SIZE].median())
    basic=p.pa.sf.covariates(t)
    ab,idx=p.pa.sf.stool(t,v["taxa"])
    check(idx.equals(t.index),"taxon coverage")
    full=np.c_[basic,p.pa.risk.habits(t),p.io.dosage(t[p.pa.risk.SIZE].to_numpy(float))]
    if miss.any().any():
        full=np.c_[full,miss.to_numpy(float)]
    return dict(t=t,ab=ab,taxa=v["taxa"],x=a.reports(t),family=t[g.FAM].to_numpy(),
                c=full,basic=basic,logs=g.logeb(ab,v["taxa"]))


def readings(t,keys):
    raw=p.pa.sf.paired(t,["lipid:"+k for k in keys])
    return {k:np.column_stack([z["lipid:"+k].to_numpy(float) for z in raw]) for k in keys}


def stored(v,keys):
    values=readings(v["t"],keys)
    result={}
    meta={}
    for k,y in values.items():
        ok=np.isfinite(y).all(1)
        row=dict(n=g.count(ok),prior=g.count(np.isfinite(y[:,0])),follow=g.count(np.isfinite(y[:,1])))
        if ok.sum()>=a.MIN and min(np.unique(q).size for q in y[ok].T)>=10:
            result[k]=y
        meta[k]=row
    return result,meta


def individual(v,key,y,stage):
    # Retain all participants with follow-up if the first value is not needed.
    x=v["x"][key].to_numpy(float)
    ok=np.isfinite(x)&np.isfinite(y[:,1])
    if stage!="all":
        ok&=np.isfinite(y[:,0])
    if not a.eligible(x[ok],key in a.CHOICES):
        return
    z=a.exposure(x[ok],key in a.CHOICES)
    m=p.io.dosage(v["logs"][ok])
    c=v["c"][ok]
    h=p.groups(v["family"][ok])
    result=p.zscore(y[ok,1])
    if stage=="conditioned":
        c=np.c_[c,p.zscore(y[ok,0])]
    if stage=="delta":
        result-=(y[ok,0]-y[ok,0].mean())/y[ok,1].std(ddof=1)
    first=a.marginal(v["c"][ok],z,m,h)
    resp=f.fit(c,z,m,h,result,False)
    inter=f.fit(c,z,m,h,result)
    for k in g.SPECIES:
        first[k]["ab"]=first[k]["beta"]*resp[k]["beta"]
    return dict(a=first,b=resp,modify=inter,n=len(z))
