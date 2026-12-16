"""Check instrument scales, detection and structural TAG trends.

Keep the stored instrument intensity unchanged or replace each species by
its rank relative to independent discovery families. No additional log on
these measurements. Treat observed zeros as observations. The data
dictionary describes transformed intensities and no concentration units.
    python -B profiles/serum_scales.py
"""
import os
from pathlib import Path
import sweep as s
import serum_forward as m
import serum_species as sp
import fiber_tags as ft
import numpy as np
import pandas as pd
from inventory import WORK, raw, check, write, sha

OUT=WORK/"serum_scales"
METHODS=("stored","rank")


def metadata():
    root=raw("lipid").parent/"metadata"
    file=root/"serum_lipidomics_data_dictionary.csv"
    d=pd.read_csv(file,dtype=str)
    fields=d[d.tabular_field_name.str.startswith("tag_",na=False)]
    check(len(fields)>0 and fields.units.eq("Intensity (log10)").all()
          and fields.transformation.eq("log1p").all(),"instrument metadata changed")
    return sha(file)


def trends(training,pair,tags,kind):
    labels=list(tags)+sorted(ft.PRIOR)
    k=["lipid:tag_"+n for n in labels]
    t=pd.concat([training[k],pair[0][k],pair[1][k]],ignore_index=True)
    t.columns=labels
    ref=pd.Series(np.arange(len(t))<len(training))
    n=len(pair[0])
    check(len(pair[1])==n and kind in METHODS,"paired lengths")
    if kind=="rank":
        z=ft.norm(t,ref,True)
    else:
        z=t-t.loc[ref].mean()
    v=z.loc[~ref]
    mat=v[tags].to_numpy(float).reshape(2,n,-1)
    # Both gradients within a person use the exact same set of species.
    common=np.isfinite(mat).all(axis=0)
    keep=np.where(common,mat,np.nan)
    h=ft.design(tags)
    slopes=np.stack([ft.regress(y,h) for y in keep],axis=1)
    out={k:slopes[:,:,i] for i,k in enumerate(ft.AXES)}
    for k in sorted(ft.PRIOR):
        out[k]=v[k].to_numpy(float).reshape(2,n).T
    return out


def support(waves,recipe,train):
    labels,limits,w,_=recipe
    v=np.stack([z[labels].to_numpy(float) for z in waves],axis=1)
    obs=np.isfinite(v)
    common=obs.all(axis=1)
    tr=train.loc[train[labels].notna().any(axis=1),labels]
    high=tr.notna().mean().to_numpy()>=.99
    s0=np.stack([s.scale_apply(z,limits)[0] for z in v.transpose(1,0,2)],axis=1)
    covered=common.mean(axis=1)>=s.MIN_FRACTION
    common_score=np.where(covered[:,None],(s0*common[:,None,:])@w,np.nan)
    dense=np.full_like(common_score,np.nan)
    if high.sum()>=10:
        dense=np.where(common[:,high].all(axis=1)[:,None],s0[:,:,high]@w[high],np.nan)
    coverage=obs.mean(axis=2)
    # A person-specific coverage count is an assay diagnostic.
    return dict(common=common_score,complete99=dense,detection=coverage),int(high.sum())


def run(t,waves,parts,tags):
    d,_,_,_,_,_,_,_,spec,fit=parts
    tr=s.training_panel(d.loc[d.role.eq("discovery")]).loc[d.index[fit]]
    labels=["lipid:tag_"+k for k in list(tags)+sorted(ft.PRIOR)]
    pair=m.paired(t,labels)
    data={}
    for kind in METHODS:
        values=trends(tr,pair,tags,kind)
        data.update({kind+"."+k:v for k,v in values.items()})
    other,n=support(waves,spec[("lipid","fiber")],tr)
    # Keep the all-assayed count and repeat on the actual score-training sample.
    cols=spec[("lipid","fiber")][0]
    cgm=spec[("cgm","fiber")][0]
    active=(d.loc[tr.index,"device"].notna()&(tr[cols].notna().mean(axis=1)>=s.MIN_FRACTION)
            &(tr[cgm].notna().mean(axis=1)>=s.MIN_FRACTION))
    check(int(active.sum())==spec[("lipid","fiber")][-1],"joint training population")
    joint,n2=support(waves,spec[("lipid","fiber")],tr.loc[active])
    data.update(other)
    data["complete99_joint"]=joint["complete99"]
    n=[n,n2]
    rows={k:sp.fit(t,v) for k,v in data.items()}
    sp.adjust(rows)
    return rows,n


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=sp.OUT/"estimates.json"
    info=s.get(parent)
    check(info["code"]==sha(Path(sp.__file__)),"species analysis")
    dictionary=metadata()
    t,waves,_,parts=m.locked()
    ok=m.selected(t)
    rows,n=run(t.loc[ok],[w.loc[ok] for w in waves],parts,info["tags"])
    print("DENSE",n)
    for k,r in rows.items():
        if "tests" in r:
            v=r["tests"]
            print(k,r["n"],round(r["retest"],3),
                  *(round(v[j][key],6) for j in m.TESTS for key in ("ab","joint","holm","q")))
        else:
            print(k,"insufficient observations")
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),dictionary=dictionary,dense=n,rows=rows))
    print("SERUM SCALES VERIFIED",sha(dest))


if __name__=="__main__":
    main()
