"""Check which same-day NMR measurements carry the serum score.

Refit calibration regressions inside paired family bootstrap draws while
holding training-only QC, reference scales and serum weights fixed. Compare
with 1, 4 and 7 variables from the SAME NMR panel. Apply the full projection
and its residual after four measurements to both dates. Proxies do not
establish longitudinal molecular lipid changes.
    python -B profiles/fiber_calibration.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_anchor as a
import fiber_bridge as b
import fiber_calendar as fc
import fiber_forward as f
import fiber_nmr as n
from refit import resample
from inventory import WORK, FAM, check, sha, write
from paths import adjusted
import numpy as np
import pandas as pd

OUT=WORK/"fiber_calibration"
SEED=542011
DRAWS=1999
BASIC=("total_tg","hdl_c","ldl_c","total_c","apob","apoa1","vldl_tg")
NAMES=("tg","four","seven","panel","extra")


def calibrate(x,y,w):
    """The three smaller regressions are OLS. The full one uses frozen ridge."""
    check(x.shape[1]>=7 and len(x)==len(y) and w.shape[1]==x.shape[1],"features")
    v=np.column_stack([np.ones(len(x)),x[:,:7]])
    h=np.column_stack([np.ones(len(w)),w[:,:7]])
    pred=[h[:,:k]@np.linalg.lstsq(v[:,:k],y,rcond=None)[0] for k in (2,5,8)]
    beta,base=n.model(x,y)
    panel=w@beta+base
    coef=np.linalg.lstsq(v[:,:5],x@beta+base,rcond=None)[0]
    return np.column_stack([*pred,panel,panel-h[:,:5]@coef])


def metrics(z,u,w):
    """Paired gain in held-out R squared. Partial correlation is descriptive."""
    den=np.sum((z-z.mean())**2)
    check(den>1.e-10 and u.shape==(len(z),5),"prediction metric")
    r2=1.-np.sum((u[:,:4]-z[:,None])**2,axis=0)/den
    v=np.column_stack([np.ones(len(z)),w[:,:4]])
    both=np.column_stack([z,u[:,3]])
    resid=both-v@np.linalg.lstsq(v,both,rcond=None)[0]
    r=np.corrcoef(both.T)[0,1]
    partial=np.corrcoef(resid.T)[0,1]
    return dict(r=r,partial=partial,**dict(zip(NAMES[:4],r2,strict=True)),
                gain_tg=r2[3]-r2[0],gain_four=r2[3]-r2[1],gain_seven=r2[3]-r2[2])


def bootstrap(train,test,draws=DRAWS):
    x,y,gt=train
    w,z,gv=test
    point=metrics(z,calibrate(x,y,w),w)
    cube=np.empty((draws,len(point)))
    rng=np.random.default_rng(SEED)
    for j in range(draws):
        it=resample(gt,rng)
        iv=resample(gv,rng)
        row=metrics(z[iv],calibrate(x[it],y[it],w[iv]),w[iv])
        cube[j]=list(row.values())
    check(np.isfinite(cube).all(),"bootstrap variation")
    out={}
    for (k,v),col in zip(point.items(),cube.T,strict=True):
        p=.025/3 if k.startswith("gain_") else .025
        out[k]=dict(value=round(float(v),9),ci=np.quantile(col,[.025,.975]).round(9).tolist(),
                    limits=np.quantile(col,[p,1-p]).round(9).tolist())
    return out


def prepare(d,cal,tr,ev,ab):
    target=b.matched_scores(d,tr,ev,ab)
    z=cal["nmr_total_tg"]
    cols=[k.split(":",1)[1] for k in s.training_panel(d.loc[d.role.eq("discovery")])
          if s.group(k)=="nmr"]
    daily=fc.assay(d,"nmr",cols)
    past=n.match(daily,z.stool_date)
    future=n.match(daily,z.later_date)
    keep,scale=s.scale_fit(past.loc[tr,cols].to_numpy(float))
    names=[cols[i] for i in keep]
    check(set(BASIC)<=set(names),"NMR coverage")
    order=[names.index(k) for k in BASIC]+[i for i,k in enumerate(names) if k not in BASIC]
    def inputs(frame):
        valid=frame[list(BASIC)].gt(0).all(axis=1)
        x,coverage=s.scale_apply(frame[names].to_numpy(float),scale)
        return x[:,order],valid&(coverage>=s.MIN_FRACTION)
    x0,g0=inputs(past)
    x1,g1=inputs(future)
    match=g0&target.notna()&past.date.eq(d.serum_day)
    check(not set(d.loc[tr,FAM])&set(d.loc[ev,FAM]),"family split")
    def extract(use):
        g,units=pd.factorize(d.loc[use,FAM])
        check(len(units)>=100 and (g>=0).all(),"matched support")
        return x0[use],target.loc[use].to_numpy(float),g
    train=extract(tr&match)
    test=extract(ev&match)
    def project(x,good):
        y=calibrate(*train[:2],x)
        return pd.DataFrame(y,index=d.index,columns=NAMES).where(good,axis=0)
    return train,test,project(x0,g0),project(x1,g1),target


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=n.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(n.__file__)),"proxy model")
    d,cal,tr,ev,ab,_=f.input_data()
    d["serum_day"]=a.single_draw(d)
    train,test,old,new,target=prepare(d,cal,tr,ev,ab)
    counts={k:[len(y),int(g.max()+1)] for k,(_,y,g) in zip(("train","test"),(train,test),strict=True)}
    print("MATCHED",counts,train[0].shape[1])
    metrics_table=bootstrap(train,test)
    for k,v in metrics_table.items():
        print(k,v["value"],v["limits"])
    rows={mode:{k:n.evaluate(d,cal,old,new,target,k,mode) for k in ("four","panel","extra")}
          for mode in ("later","prior_serum","paired")}
    tests=[v for row in rows.values() for tab in row.values() for v in tab["tests"].values()]
    size=3*6
    for v,h in zip(tests,adjusted([w["joint"] for w in tests],size=size),strict=True):
        v["holm"]=float(h)
    for mode,row in rows.items():
        for k,tab in row.items():
            print(mode,k,tab["n"],tab["nf"],
                  " ".join("%+.4f/%.4g"%(w["ab"],w["holm"]) for w in tab["tests"].values()))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),seed=SEED,draws=DRAWS,
                    planned=size,matched=counts,metrics=metrics_table,panels=rows))
    print("CALIBRATION VERIFIED",sha(dest))


if __name__=="__main__":
    main()
