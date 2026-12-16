"""Relearn microbial scores for alternative definitions of fiber intake.

Daily mean density, pooled energy-weighted density and grams/day use the
same eligible dates. For grams/day include linear kcal as well as log kcal.
Freeze enrollment outcome definitions across exposures. Compare earlier
serum and CGM with later DXA on the same participants. Separately require
actual repeat DXA. No future assay in score training.
    python -B profiles/fiber_units.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_anchor as anchor
import fiber_partition as part
import fiber_forward as f
import numpy as np
import pandas as pd
from features import load
from inventory import PID, FAM, WORK, check, sha, write
from scores import train_score, apply_score, confounders
from paths import zscore, clipped, many, orthogonal, adjusted

OUT=WORK/"fiber_units"
UNITS=("daily","weighted","grams")


def derive(d,days):
    t=days.loc[days[PID].isin(d.index)]
    check(not t.duplicated([PID,"date"]).any() and (t.energy_kcal>0).all(),"diary dates")
    grp=t.groupby(PID)
    h=grp.agg(kcal=("energy_kcal","mean"),daily=("density","mean"),
              grams=("fiber_g","mean"),n=("date","size")).reindex(d.index)
    check(np.allclose(h.kcal,d.kcal) and np.allclose(h.daily,d.fiber)
          and np.array_equal(h.n,d.days),"intake replay")
    h["weighted"]=1000*h.grams/h.kcal
    return h[list(UNITS)]


def design(c,kcal,label):
    return np.column_stack([c,zscore(kcal/1000.)]) if label=="grams" else c


def scores(d,x,tr,ev,ab):
    c=confounders(d.loc[tr],np.ones(tr.sum(),bool))
    vals=[]
    for name in UNITS:
        cov=design(c,d.loc[tr,"kcal"].to_numpy(float),name)
        model=train_score(ab[tr],x.loc[tr,name].to_numpy(float),cov)
        vals.append(apply_score(ab[ev],model))
    check(np.allclose(vals[0],d.loc[ev,"m_fwd"]),"fiber replay")
    return pd.DataFrame(np.column_stack(vals),index=d.loc[ev].index,columns=UNITS)


def models(t,x,m,c,y,keys):
    g,fam=pd.factorize(t[FAM])
    check(len(fam)>=100 and y.shape==(len(t),len(keys)),"comparison support")
    out={}
    for k in UNITS:
        cov=design(c,t.kcal.to_numpy(float),k)
        a,z=zscore(clipped(np.column_stack([x.loc[t.index,k],m.loc[t.index,k]]))).T
        r=many(orthogonal(cov),a,z,y,g)
        obs={}
        for j,col in enumerate(keys):
            obs[col]={v:float(r[v][j]) for v in ("ab","b","total","direct","joint","sab")}
            obs[col]["a"]=float(r["a"])
        out[k]=obs
    return dict(n=len(t),nf=len(fam),results=out)


def comparable(t,x,m,cal):
    z=cal["fatmass"].loc[t.index]
    valid=anchor.eligible(t,z,"with_cgm")
    for k in ("pctfat","lean"):
        valid &= cal[k].later_date.loc[t.index].eq(z.later_date)&cal[k].later.loc[t.index].gt(0)
    a=t.loc[valid]
    cov=anchor.cov_blocks(a,z.loc[a.index],"with_cgm")
    raw=a[["score_lipid","score_cgm","meanCGM"]].to_numpy(float)
    dx=np.column_stack([cal[k].later.loc[a.index] for k in part.MEASURES])
    v,_=part.components(dx)
    y=zscore(np.column_stack([clipped(raw),v]))
    tags=["lipid","cgm","mean",*part.Y]
    full=np.column_stack([cov["size"],clipped(a[part.NUT].to_numpy(float)),a[s.BEHAV+s.MED].to_numpy(float)])
    return {p:models(a,x,m,c,y,tags) for p,c in [("common",cov["common"]),("size",cov["size"]),("rich",full)]}


def evaluate(d,x,m,cal,t):
    out=comparable(t,x,m,cal)
    for ref in ("","stool","diary"):
        z=d.loc[part.support(d,cal,ref)]
        block,sd,_=part.inputs(z,cal,ref)
        for name,(c,y) in block.items():
            if name=="full" or name in ("past_dxa","change"):
                label=(ref or "all")+"_"+name
                out[label]=models(z,x,m,c,y/sd,part.Y)
    return out


def combine(rows):
    tests=[]
    for key,z in rows.items():
        for y in z["results"]["daily"]:
            w=[z["results"][k][y] for k in UNITS]
            v=[q["ab"] for q in w]
            p=max(q["joint"] for q in w) if min(v)>0 or max(v)<0 else 1.
            tests.append(dict(sample=key,name=y,ab=v,p=p))
    for v,h in zip(tests,adjusted([k["p"] for k in tests]),strict=True):
        v["holm"]=float(h)
    return tests


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=f.OUT/"estimates.json"
    prior=part.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(f.__file__)) and
          s.get(prior)["code"]==sha(Path(part.__file__)),"inputs")
    d,cal,tr,ev,ab,_=f.input_data()
    x=derive(d,load("days.parquet"))
    m=scores(d,x,tr,ev,ab)
    t,meta=anchor.anchors(d,tr,ev,ab)
    check(meta==s.get(anchor.OUT/"estimates.json")["training"],"same assay profile")
    out=evaluate(d,x,m,cal,t)
    ref=s.get(prior)["panels"]["future"]["all"]["models"]["full"]
    for k in part.Y:
        check(np.isclose(out["all_full"]["results"]["daily"][k]["ab"],ref[k]["ab"]),"DXA replay")
    joint=combine(out)
    print("N",{k:v["n"] for k,v in out.items()})
    print("SCORE CORR",m.corr().round(4).to_numpy().tolist())
    for row in joint:
        print(row["sample"],row["name"],*["%+.4f"%i for i in row["ab"]],"H%.5g"%row["holm"])
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),partition=sha(prior),
                    correlations=m.corr().to_numpy().tolist(),models=out,joint=joint))
    print("UNITS VERIFIED",sha(dest))


if __name__=="__main__":
    main()
