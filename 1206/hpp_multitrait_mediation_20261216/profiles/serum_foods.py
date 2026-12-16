"""Fibre proxy specificity using diet-only questions and independent diary families.

Keep the gut and serum recipes fixed. Add animal foods, beverages and
reported food types to the exposure model or control for non-plant diet
patterns. Compare calibrated dietary measures in the validation panel.
Co-predicted exposures are correlated proxies, not independent nutrient
measurements. Mutual adjustment is a sensitivity analysis.
    python -B profiles/serum_foods.py
"""
from pathlib import Path
import os
import sweep as s
import serum_sensitivity as a
import serum_forward as m
import serum_cohort as co
import serum_exposure as e
import numpy as np
import pandas as pd
from inventory import KEY, PID, WORK, read, check, sha, write, date
from paths import adjusted, clipped, zscore, orthogonal

OUT=WORK/"serum_foods"
FREQUENCY=("oily_fish","non_oily_fish","processed_meat","poultry","beef","pork","lamb","cheese")
CATEGORIES=dict(vegetarian_indicator=(0,1),milk_type_used=range(1,7),spread_type_used=(0,1,3),
                add_salt_to_food=range(1,5),coffee_type=range(1,5))
DRINKS=("water","tea","coffee")
EXPOSURES=("fiber","upf","carb","protein","kcal","sodium")


def nonplant(t):
    cols=["diet_"+k+"_intake" for k in FREQUENCY]+["diet_"+k for k in CATEGORIES]
    cols.extend(v for k in DRINKS for v in co.fields(k))
    # Preserve the source spelling only at the schema boundary.
    alias={"diet_vegetarian_indicator":"diet_vegeterian_indicator"}
    cols=[alias.get(k,k) for k in cols]
    raw=co.baseline(read(co.FORM,KEY+["collection_date"]+cols,t))
    raw=raw.rename(columns={v:k for k,v in alias.items()})
    v=raw.loc[~raw.duplicated(PID,keep=False)].set_index(PID).reindex(t.index)
    check(date(v.collection_date).eq(t.question).all(),"same survey")
    return encode(v)


def encode(v):
    z={}
    for k in FREQUENCY:
        w=v["diet_"+k+"_intake"].astype(float)
        z[k]=w.where(w.between(0,5))
    for k,levels in CATEGORIES.items():
        u=v["diet_"+k]
        for j in levels:
            z[k+str(j)]=u.eq(j).astype(float)
    for k in DRINKS:
        main,choice=co.fields(k)
        num=v[main].astype(float)
        val=num.where(num.ge(0)&v[choice].isna())
        val=val.mask(num.isna()&v[choice].eq(-10),.5)
        z[k]=np.log1p(val)
    return pd.DataFrame(z,index=v.index)


def model(v,y,w):
    fit=e.learn(v,y,"diet")
    return e.transform(w,fit["scale"])@fit["weights"]+fit["intercept"],fit


def prepare(t,parts):
    d,q,tr,ev=parts[:4]
    valid=tr|ev
    src=d.loc[valid].copy()
    src["question"]=q.loc[valid,"question"]
    z=pd.concat([src[[PID,"question"]],t[[PID,"question"]]],verify_integrity=True)
    other=nonplant(z)
    plant=pd.concat([e.predictors(q.loc[valid]),e.predictors(t)],verify_integrity=True)
    check(z.index.equals(plant.index) and z.index.equals(other.index),"questionnaire matching")
    train=z.index.isin(d.index[tr])
    test=z.index.isin(d.index[ev])
    predict=~train
    fields={"full":pd.concat([plant,other],axis=1,verify_integrity=True),"other":other,
            "plant":plant}
    result=pd.DataFrame(index=z.index[predict])
    metrics={}
    specs={}
    for mode,w in fields.items():
        v=w.to_numpy(float)
        for k in EXPOSURES:
            label=mode+"_"+k
            y=d.loc[d.index.intersection(z.index),k].reindex(z.index)
            rows=train&y.notna().to_numpy()
            check(rows.sum()>=500,"diary training")
            b,spec=model(v[rows],y.loc[rows].to_numpy(float),v[predict])
            specs[label]=spec
            result[label]=b
            idx=z.index[test]
            metrics[label]=e.metrics(d.loc[idx],result.loc[idx,label],y.loc[idx])
    check(np.allclose(result.loc[t.index,"plant_fiber"],t.x_predicted),"original exposure")
    return result.loc[t.index],metrics,e.stamp(specs)


def one(t,c,x,controls=None):
    u=t.copy()
    u["x_new"]=x
    if controls is not None:
        c=np.column_stack([c,zscore(clipped(controls.to_numpy(float)))])
    v=zscore(clipped(x.to_numpy(float)))
    q=orthogonal(c)
    fit=a.test(u,c,"new")
    fit["retained"]=float(np.linalg.norm(v-q@(q.T@v))**2/(v@v))
    return fit


def checks(t,z):
    c=a.designs(t)
    core=c["basic"]
    other=z[["other_"+k for k in EXPOSURES]]
    all_nutrients=["full_"+k for k in EXPOSURES]
    out={}
    for k in ("plant","full","other"):
        out[k]=one(t,core,z[k+"_fiber"])
    out["adjust_other"]=one(t,core,z.plant_fiber,other)
    out["clinical_other"]=one(t,c["combined"],z.plant_fiber,other)
    out["full_clinical"]=one(t,c["combined"],z.full_fiber)
    for k in all_nutrients:
        out["alone_"+k]=one(t,core,z[k])
        out["given_"+k]=one(t,core,z[k],z[[w for w in all_nutrients if w!=k]])
    del out["alone_full_fiber"]
    for key in ("full_upf","full_carb"):
        out["pair_"+key]=one(t,core,z.full_fiber,z[[key]])
    terms=[r["tests"][k] for r in out.values() for k in m.TESTS]
    for v,ph in zip(terms,adjusted([r["joint"] for r in terms]),strict=True):
        v["holm"]=float(ph)
    return out


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=a.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(a.__file__)),"exposure sensitivity")
    t,_,_,parts=m.locked()
    v=a.enrich(t.loc[m.selected(t)]).dropna(subset=a.SIZE)
    z,metrics,stamp=prepare(v,parts)
    for k in EXPOSURES:
        print("VALIDATE",k,*(round(metrics[q+"_"+k]["r"],5) for q in ("plant","full","other")),
              round(metrics["full_"+k]["r2"],5),round(z.full_fiber.corr(z["full_"+k]),5))
    rows=checks(v,z)
    for k,page in rows.items():
        r=page["tests"]
        print(k,round(page["retained"],5),*(round(r["follow"][j],6) for j in ("a","b","ab","joint","holm")),
              *(round(r["conditioned"][j],6) for j in ("ab","joint","holm")),round(r["change"]["ab"],6))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),n=len(v),metrics=metrics,
                    model=stamp,rows=rows))
    print("SERUM FOODS VERIFIED",sha(dest))


if __name__=="__main__":
    main()
