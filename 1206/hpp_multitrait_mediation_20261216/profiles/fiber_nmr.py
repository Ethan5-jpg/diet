"""Compare measured follow-up NMR with an independently calibrated serum proxy.

Use date- and array-specific QC and exact same-draw dates for cross-assay
calibration. No validation families in either training step. Apply unchanged
weights to later NMR, separately from univariate NMR measurements. A score
predicted from NMR is not measured follow-up serum lipidomics.
    python -B profiles/fiber_nmr.py
"""
import os
from pathlib import Path
import sweep as s
import fiber_anchor as a
import fiber_bridge as b
import fiber_calendar as fc
import fiber_forward as f
import numpy as np
import pandas as pd
from inventory import FAM, PID, WORK, check, sha, write
from scores import confounders
from paths import clipped, zscore, adjusted, orthogonal

OUT=WORK/"fiber_nmr"
LABELS=("serum_projection","gut_projection","total_tg","vldl_tg","vldl_particles",
        "tg_per_particle","apob_apoa1","glyca")
PENALTY=1.
PAIRED_MIN=60


def match(rows,days):
    check(not rows.duplicated([PID,"date"]).any(),"NMR days")
    z=rows.loc[rows.date.eq(rows[PID].map(days))].set_index(PID).reindex(days.index)
    check((z.date.isna()|z.date.eq(days)).all(),"NMR match")
    return z


def model(x,y):
    """Use only training rows. Treat missing z values as zero after scaling."""
    center=x.mean(0)
    gram=(x-center).T@(x-center)
    coef=np.linalg.solve(gram+PENALTY*len(x)*np.eye(x.shape[1]),(x-center).T@(y-y.mean()))
    return coef,float(y.mean()-center@coef)


def extract(z,values):
    lab=z[["total_tg","vldl_tg","vldl_p","apob","apoa1","glyca"]].astype(float)
    check((lab.isna()|lab.gt(0)).all().all(),"invalid analytic values")
    v=np.log(lab)
    h=v.vldl_tg-v.vldl_p
    return pd.DataFrame(dict(zip(LABELS,(*values,v.total_tg,v.vldl_tg,v.vldl_p,h,v.apob-v.apoa1,v.glyca),
                                 strict=True)),index=z.index)


def train(d,cal,tr,ev,ab):
    z=cal["nmr_total_tg"]
    cols=[k.split(":",1)[1] for k in s.training_panel(d.loc[d.role.eq("discovery")])
          if s.group(k)=="nmr"]
    daily=fc.assay(d,"nmr",cols)
    past=match(daily,z.stool_date)
    future=match(daily,z.later_date)
    check(np.allclose(past.total_tg,z.stool,equal_nan=True) and
          np.allclose(future.total_tg,z.later,equal_nan=True),"timing check")
    s0=b.matched_scores(d,tr,ev,ab)
    good=s0.notna()&d.serum_day.eq(past.date)
    idx,limits=s.scale_fit(past.loc[tr,cols].to_numpy(float))
    use=[cols[i] for i in idx]
    x,cov=s.scale_apply(past[use].to_numpy(float),limits)
    ok=tr&(cov>=s.MIN_FRACTION)
    aligned=ok&good
    check(d.loc[aligned,FAM].nunique()>=125 and not set(d.loc[ok,FAM])&set(d.loc[ev,FAM]),"bridge")
    beta,intercept=model(x[aligned],s0.loc[aligned].to_numpy(float))
    m=pd.Series(a.training_score(d.loc[tr],ab[tr]),index=d.loc[tr].index).reindex(d.index)
    t=d.loc[ok]
    c=np.column_stack([confounders(t,np.ones(len(t),bool)),t[s.FOLD].to_numpy(float),
                       cov[ok],clipped(t.fiber.to_numpy(float))])
    gut=s.ridge_direction(x[ok],zscore(clipped(m[ok].to_numpy(float))),c)
    def score(frame):
        v,cov=s.scale_apply(frame[use].to_numpy(float),limits)
        present=cov>=s.MIN_FRACTION
        vals=[np.where(present,w,np.nan) for w in (v@beta+intercept,v@gut)]
        return extract(frame,vals)
    old,new=score(past),score(future)
    val=b.validation(d,old.serum_projection,s0,past,ev&good)
    meta=dict(assays=len(use),gut_training=int(ok.sum()),serum_training=int(aligned.sum()),validation=val)
    return old,new,s0,meta


def evaluate(d,cal,old,new,s0,k,mode):
    z=cal["nmr_total_tg"]
    use=d.m_fwd.notna()&new[k].notna()
    if mode=="paired":
        use &= old[k].notna()
    if mode=="prior_serum":
        use &= s0.notna()
    t=d.loc[use]
    g,units=pd.factorize(t[FAM])
    info=dict(n=len(t),nf=len(units),tests={})
    if len(units)<(PAIRED_MIN if mode=="paired" else f.MIN):
        return info
    ref="stool" if mode=="paired" else ""
    c=f.covariates(t,z.loc[t.index],ref)
    if mode=="prior_serum":
        c=np.column_stack([c,clipped(s0.loc[use].to_numpy(float))])
    info["rank"]=orthogonal(c).shape[1]
    if info["rank"]*2+6>len(units):
        return info
    x,m=zscore(clipped(t[["fiber","m_fwd"]].to_numpy(float))).T
    matrix=np.column_stack([frame.loc[use,k] for frame in ([old,new] if ref else [new])])
    v=np.clip(matrix,*np.quantile(matrix,[.01,.99]))
    y=(v-v.mean(0))/v[:,-1].std(ddof=1)
    info["tests"]=f.series(c,x,m,y,g)
    info["days"]=float((z.later_date.loc[use]-t.gut_date).dt.days.median())
    if ref:
        info["repeat"]=float(np.corrcoef(y.T)[0,1])
    return info


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=b.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(b.__file__)),"serum definitions")
    d,cal,tr,ev,ab,_=f.input_data()
    d["serum_day"]=a.single_draw(d)
    old,new,s0,meta=train(d,cal,tr,ev,ab)
    print("TRAIN",meta)
    rows={mode:{k:evaluate(d,cal,old,new,s0,k,mode) for k in LABELS}
          for mode in ("later","prior_serum","paired")}
    size=len(LABELS)*6
    tests=[v for row in rows.values() for tab in row.values() for v in tab["tests"].values()]
    for v,h in zip(tests,adjusted([w["joint"] for w in tests],size=size),strict=True):
        v["holm"]=float(h)
    print("NMR",len(tests),size)
    for mode,row in rows.items():
        for k,tab in row.items():
            print(mode,k,tab["n"],tab["nf"],
                  " ".join("%+.4f/%.4g"%(w["ab"],w["holm"]) for w in tab["tests"].values()))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),planned=size,training=meta,panels=rows))
    print("NMR VERIFIED",sha(dest))


if __name__=="__main__":
    main()
