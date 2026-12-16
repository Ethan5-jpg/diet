"""Measured paired lipid species and prespecified serum profile components.

Use the original three TAGs, the other TAG axes and the frozen class splits.
All evaluations use both waves and the same temporal rules. The score halves
are defined on development loadings. They use one cohort, not independent
replications. Estimate additive class contributions in common outcome units.
    python -B profiles/serum_species.py
"""
import os
import re
from pathlib import Path
import sweep as s
import serum_forward as m
import lipid_sets as ls
import fiber_tags as ft
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, write, sha
from paths import clipped, zscore, adjusted, many, orthogonal

OUT=WORK/"serum_species"
CLASSES=("tag","fa","other")


def masks(names,weight):
    groups=ls.partition(names,weight)
    others=groups["minus_both"]
    by_class=np.array([groups["tag_only"],groups["fa_only"],others]).T
    check((by_class.sum(axis=1)==1).all(),"class partition")
    return groups,by_class


def class_parts(waves,recipe):
    names,lim,weight,_=recipe
    groups,by=masks(names,weight)
    raw=[w[names].to_numpy(float) for w in waves]
    parts=np.stack([s.scale_apply(v,lim)[0]*weight for v in raw],axis=1)
    cover=np.stack([np.isfinite(v) for v in raw],axis=1)
    return groups,by,parts,cover


def axes(tr,waves):
    cols=[k for k in tr if re.fullmatch(r"lipid:tag_\d+:\d+",k)]
    v=pd.concat([z[cols] for z in [tr,*waves]],ignore_index=True)
    v.columns=[k.split("_",1)[1] for k in cols]
    use=pd.Series(np.arange(len(v))<len(tr),index=v.index)
    z,fitted=ft.features(v,use)
    n=len(waves[0])
    endpoints={}
    for k in sorted(ft.PRIOR):
        a=v[k].iloc[len(tr):]
        endpoints["log_"+k]=np.log(a.where(a.gt(0))).to_numpy().reshape(2,n).T
    for k in ft.AXES:
        endpoints["other_"+k]=z["log_"+k].iloc[len(tr):].to_numpy().reshape(2,n).T
    return endpoints,fitted


def fit(t,v):
    ok=np.isfinite(v).all(axis=1)
    u=t.loc[ok]
    g,fam=pd.factorize(u[FAM])
    out=dict(n=len(u),nf=len(fam))
    if len(fam)<m.MIN or min(v[ok].std(axis=0))<=1.e-10:
        return out
    c=m.covariates(u)
    x,z=zscore(clipped(u[["x_predicted","micro"]].to_numpy(float))).T
    y=m.scaled(v[ok])
    out["retest"]=float(np.corrcoef(y.T)[0,1])
    out["tests"]=m.f.series(c,x,z,y,g)
    return out


def contribution(t,parts,by):
    # Do not clip the aggregate in this additive identity. The component
    # intensities already use the discovery winsorization and scaling.
    c=m.covariates(t)
    g=pd.factorize(t[FAM])[0]
    x,z=zscore(clipped(t[["x_predicted","micro"]].to_numpy(float))).T
    totals=parts.sum(axis=-1)
    check(np.allclose(totals,t[["serum0","serum1"]].to_numpy(float)),"score replay")
    v=np.concatenate([parts@by,totals[:,:,None]],axis=2)/totals[:,1].std(ddof=1)
    probes={"prior":(v[:,0],c),"follow":(v[:,1],c),"change":(v[:,1]-v[:,0],c),
            "conditioned":(v[:,1],np.column_stack([c,v[:,0,-1]]))}
    out={}
    for key,(y,h) in probes.items():
        r=many(orthogonal(h),x,z,y,g)
        check(np.isclose(r["ab"][:-1].sum(),r["ab"][-1]),"component partition")
        out[key]={k:{a:float(r[a][j]) for a in ("ab","b","joint","sab")}
                  for j,k in enumerate([*CLASSES,"total"])}
    return out


def adjust(rows):
    terms=[r["tests"][k] for r in rows.values() if "tests" in r for k in m.TESTS]
    p=[v["joint"] for v in terms]
    for name,method in (("holm","holm"),("q","bh")):
        for v,a in zip(terms,adjusted(p,method,size=len(rows)*len(m.TESTS))):
            v[name]=float(a)


def analyze(t,waves,parts):
    d,_,_,_,_,_,_,_,spec,fitmask=parts
    training=s.training_panel(d.loc[d.role.eq("discovery")]).loc[d.index[fitmask]]
    tagcols=[k for k in training if re.fullmatch(r"lipid:tag_\d+:\d+",k)]
    paired=m.paired(t,tagcols)
    labels,tags=axes(training,paired)
    recipe=spec[("lipid","fiber")]
    groups,by,y,cover=class_parts(waves,recipe)
    labels.update({k:np.where(cover[:,:,ix].mean(axis=-1)>=.80,
                              y[:,:,ix].sum(axis=-1),np.nan) for k,ix in groups.items() if k!="all"})
    rows={k:fit(t,z) for k,z in labels.items()}
    adjust(rows)
    return rows,contribution(t,y,by),tags,dict(zip(CLASSES,by.sum(axis=0).tolist()))


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=m.OUT/"estimates.json"
    t,waves,_,parts=m.locked()
    ok=m.selected(t)
    rows,add,tags,counts=analyze(t.loc[ok],[w.loc[ok] for w in waves],parts)
    print("AXES",len(tags),"CLASSES",counts)
    for k,r in rows.items():
        if "tests" in r:
            v=r["tests"]
            print(k,r["n"],round(r["retest"],3),
                  *(round(v[j][key],6) for j in m.TESTS for key in ("ab","joint","holm","q")))
        else:
            print(k,"insufficient observations")
    for k,v in add.items():
        print("ADDITIVE",k,*(round(r["ab"],6) for r in v.values()))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),tags=tags,counts=counts,rows=rows,
                    additive=add,classes=sha(Path(ls.__file__)),axes=sha(Path(ft.__file__))))
    print("SERUM SPECIES VERIFIED",sha(dest))


if __name__=="__main__":
    main()
