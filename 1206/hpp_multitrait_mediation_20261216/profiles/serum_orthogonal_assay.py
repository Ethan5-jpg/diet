"""Check the prospective direction on a different analytical platform.

Calibrate an NMR analogue of the serum score from same-day assays in the
discovery cohort. Assess agreement on held-out earlier blood samples. Use
later NMR only in families without a second lipidomics panel. Four-analyte
and residual projections are comparisons. These are surrogate endpoints
and are never substituted for actual molecular lipid measurements.
    python -B profiles/serum_orthogonal_assay.py
"""
import os
from pathlib import Path
import sweep as s
import fiber_calibration as cross
import fiber_nmr as n
import serum_clinical as h
import serum_extension as ext
import serum_diaries as diary
import serum_forward as m
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, write, sha
from paths import adjusted

OUT=WORK/"serum_orthogonal_assay"
ENDPOINTS=("panel","four","extra")
STAGES=("follow","prior_serum","conditioned","change")
SPECS=("basic","clinical","full_food")


def design(train,cols):
    keep,limits=s.scale_fit(train[cols].to_numpy(float))
    names=[cols[i] for i in keep]
    check(set(cross.BASIC)<=set(names),"seven analytes")
    order=[names.index(k) for k in cross.BASIC]+[i for i,k in enumerate(names) if k not in cross.BASIC]
    def apply(v):
        x,cover=s.scale_apply(v[names].to_numpy(float),limits)
        present=v[list(cross.BASIC)].gt(0).all(axis=1)&(cover>=s.MIN_FRACTION)
        return x[:,order],present
    return apply


def samples(t,day,cols):
    frame=ext.fc.assay(t,"nmr",cols)
    return n.match(frame,day),frame


def training(info):
    (d,fit,dev),_,_,_,spec,family=info
    rule=spec[("lipid","fiber")]
    v=d.loc[fit]
    cols=[k.split(":",1)[1] for k in dev if s.group(k)=="nmr"]
    day=m.a.single_draw(v)
    earlier=m.a.before(v,day,"stool")
    serum=pd.Series(s.score_profile(dev,rule)[0],index=v.index).where(earlier)
    daily=ext.fc.assay(v,"nmr",cols)
    prior=ext.fc.windows(v,daily,"total_tg")
    # Assess availability and fit feature scales in all earlier training
    # NMR samples. Learn regression weights only in same-day assay pairs.
    apply=design(n.match(daily,prior.stool_date),cols)
    z=n.match(daily,day.where(earlier))
    x,use=apply(z)
    ok=use&serum.notna()&day.eq(z.date)
    g,fam=pd.factorize(family.loc[v.index[ok]])
    check(len(fam)>=100 and g.min()==0,"training families")
    train=x[ok],serum.loc[ok].to_numpy(float),g
    return rule,cols,apply,train


def prepare():
    u,cal,info=h.prepare()
    rule,cols,apply,train=training(info)
    first=m.a.single_draw(u)
    earlier=first.lt(u.gut_date)&(u.question-first).dt.days.le(730)
    serum=diary.baseline(u,rule).where(earlier)
    same,daily=samples(u,first.where(earlier),cols)
    score,have=apply(same)
    matched=serum.notna()&have&first.eq(same.date)
    gv,fam=pd.factorize(u.loc[matched,FAM])
    check(len(fam)>=100,"same-draw agreement")
    test=score[matched],serum.loc[matched].to_numpy(float),gv
    metrics=cross.metrics(test[1],cross.calibrate(*train[:2],test[0]),test[0])
    z=cal["nmr_total_tg"]
    def project(key):
        frame=n.match(daily,z[key+"_date"])
        check(np.allclose(frame.total_tg,z[key],equal_nan=True),"NMR dates")
        x,valid=apply(frame)
        v=cross.calibrate(*train[:2],x)
        return pd.DataFrame(v,index=u.index,columns=cross.NAMES).where(valid,axis=0)
    old,new=project("stool"),project("later")
    # Do not combine families with repeat lipidomics with the NMR validation.
    reserved=u[FAM].isin(info[-1].loc[m.co.serum_dates().index])
    include=~reserved&new.panel.notna()&u[h.a.SIZE].notna().all(axis=1)
    v=u.loc[include].assign(prior_serum=serum.loc[include])
    check(not set(v[FAM])&set(u.loc[reserved,FAM]),"duplicate families")
    tables={}
    for k in ENDPOINTS:
        q=z.loc[v.index].copy()
        q["stool"]=old.loc[v.index,k]
        q["later"]=new.loc[v.index,k]
        tables[k]=q
    meta=dict(columns=train[0].shape[1],train=len(train[1]),test=len(test[1]),nf=len(fam),
              agreement={k:float(z) for k,z in metrics.items()})
    return v,tables,meta


def estimate(t,tables):
    check(t[FAM].nunique()>=ext.MIN,"NMR study size")
    output={}
    terms=[]
    specs=h.models(t)
    for k,z in tables.items():
        for name,idx in zip(SPECS,(0,2,3),strict=True):
            v,ctrl=specs[idx]
            past=v.prior_serum.to_numpy(float)[:,None]
            more=past if ctrl is None else np.column_stack([ctrl,past])
            single=ext.fit(v,z,k,False,ctrl)
            given=ext.fit(v,z,k,False,more)
            paired=ext.fit(v,z,k,True,ctrl)
            tests={}
            for label,tab,stat in zip(STAGES,(single,given,paired,paired),
                                      ("follow","follow","conditioned","change"),strict=True):
                if "tests" in tab:
                    tests[label]=tab["tests"][stat]
                    terms.append(tests[label])
            output[k+"."+name]=dict(tests=tests,days=single["days"],
                                      counts=[w["n"] for w in (single,given,paired)])
    grid=len(ENDPOINTS)*len(SPECS)*len(STAGES)
    for v,p in zip(terms,adjusted([r["joint"] for r in terms],size=grid),strict=True):
        v["holm"]=float(p)
    return output


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=h.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(h.__file__)),"clinical coding")
    t,tables,meta=prepare()
    rows=estimate(t,tables)
    print("MATCHED",meta)
    for k,r in rows.items():
        print(k,r["counts"],r["days"],*[np.round([v[f] for f in ("ab","joint","holm")],6).tolist()
                                      for v in r["tests"].values()])
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),calibration=sha(Path(cross.__file__)),
                    diaries=sha(Path(diary.__file__)),meta=meta,rows=rows))
    print("SERUM CROSS ASSAY VERIFIED",sha(dest))


if __name__=="__main__":
    main()
