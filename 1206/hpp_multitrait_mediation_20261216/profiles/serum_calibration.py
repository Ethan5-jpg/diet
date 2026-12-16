"""Compare three dietary calibration models using independent diary families.

Use the original food proxy, the broader survey, and joint calibration of
fibre density and UPF lower bound. All share the same validation and receiver
families in each bootstrap draw. Requires a transportable conditional mean
and no residual proxy effect given diet, gut and covariates. Validate diet
tracking separately with later logs, never used as baseline exposure.
    python -B profiles/serum_calibration.py
"""
import os
from pathlib import Path
import sweep as s
import serum_order_refit as h
import serum_foods as f
import serum_forward as m
import serum_diaries as d
import serum_intervals as b
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, write, sha
from paths import clipped

OUT=WORK/"serum_calibration"
UNITS=np.array([5.,10.])
MODES={"plant":(0,),"full":(1,),"joint":(1,2)}
DRAWS=4999
SEED=897419


def prepare():
    t,_,_,parts=m.locked()
    t=t.loc[m.selected(t)].copy()
    v=d.validation(parts)
    data,q,tr=parts[:3]
    w=pd.concat([q.loc[v.index].assign(**{m.PID:v[m.PID]}),t],verify_integrity=True)
    src=h.food_matrix(w,data,q,tr)
    full=h.calibrated(src,np.arange(len(src[0])))
    food=pd.DataFrame(full,index=w.index,columns=["full_fiber","full_upf"])
    z,_,stamp=f.prepare(t,parts)
    check(stamp==s.get(f.OUT/"estimates.json")["model"] and
          np.allclose(z[food.columns],food.loc[t.index]),"extended model replay")
    t=t.join(food.loc[t.index])
    v=v.join(food.loc[v.index])
    check(v.upf.notna().all() and not set(t[FAM])&set(v[FAM]),"both dietary targets")
    return v,t


def tracking(v,t):
    matched=m.e.diary(t)
    stats={}
    for mode in ("x_predicted","full_fiber","full_upf"):
        target="fiber" if mode!="full_upf" else "upf"
        stats[mode]=m.e.metrics(v,v[mode],v[target])
        if target=="fiber":
            stats["later_"+mode]=m.e.metrics(t,t[mode],matched.fiber)
    return stats


def arrays(v,t):
    names=["x_predicted","full_fiber","full_upf"]
    units=UNITS[[0,0,1]]
    a=clipped(v[["fiber","upf"]].to_numpy(float))/UNITS
    w=v[names].to_numpy(float)/units
    x=t[names].to_numpy(float)/units
    u=v.micro.to_numpy(float)
    z=t.micro.to_numpy(float)
    return ((d.design(v),a,w,u,v.serum0.to_numpy(float)),
            (m.covariates(t),x,z,t[["serum0","serum1"]].to_numpy(float)))


def regression(a,w,u,x,z,y):
    """All arrays residualized on covariates. Y may have more than one column."""
    p=w.shape[1]
    check(a.shape==w.shape and x.shape[1]==p and y.ndim==2,"dimensions")
    source=np.linalg.lstsq(np.column_stack([w,u]),a,rcond=None)[0]
    beta=np.linalg.lstsq(np.column_stack([x,z]),y,rcond=None)[0]
    alpha=np.linalg.lstsq(a,u,rcond=None)[0]
    proxy=np.linalg.lstsq(w,u,rcond=None)[0]
    observed=np.linalg.lstsq(x,z,rcond=None)[0]
    singular=np.linalg.svd(source[:p],compute_uv=False)
    check(singular[-1]>1.e-6,"singular calibration")
    direct=np.linalg.solve(source[:p],beta[:p])
    corrected=beta[-1]-source[-1]@direct
    out=dict(smin=singular[-1],condition=singular[0]/singular[-1],a=alpha[0],
             proxy_a=proxy[0],target_a=observed[0],calibration=source[0,0],m_coef=source[-1,0])
    if p>1:
        out.update(a_upf=alpha[1],cal_upf=source[1,1])
    values=[]
    for j in range(y.shape[1]):
        row=dict(b_observed=beta[-1,j],b=corrected[j],direct=direct[0,j],
                 ab=alpha[0]*corrected[j],ab_raw=alpha[0]*beta[-1,j])
        if p>1:
            row.update(ab_upf=alpha[1]*corrected[j],direct_upf=direct[1,j])
        values.append(row)
    return out,values


def estimates(source,receiver):
    c,a,w,u,l=source
    h,x,z,y=receiver
    y=m.scaled(y)
    results={}
    for previous in (False,True):
        ix=np.isfinite(l) if previous else np.ones(len(c),bool)
        cc=np.column_stack([c[ix],l[ix]]) if previous else c
        hh=np.column_stack([h,y[:,0]]) if previous else h
        value=y[:,1:] if previous else np.column_stack([y[:,1],y[:,1]-y[:,0]])
        source0=b.residual(cc,np.column_stack([a,w,u])[ix])
        target=b.residual(hh,np.column_stack([x,z,value]))
        for key,ind in MODES.items():
            p=len(ind)
            cols=list(ind)
            info,vals=regression(source0[:,:p],source0[:,2:5][:,cols],source0[:,5],
                                 target[:,cols],target[:,3],target[:,4:])
            labels=["conditioned"] if previous else ["follow","change"]
            for term,r in zip(labels,vals,strict=True):
                results.update({key+"."+term+"."+k:v for k,v in {**info,**r}.items()})
    for k in MODES:
        results[k+".stool"]=results[k+".follow.a"]*results[k+".conditioned.b"]
    for k in ("follow.ab","conditioned.ab","change.ab","stool"):
        for i,j in (("full","plant"),("joint","full")):
            results[i+"_minus_"+j+"."+k]=results[i+"."+k]-results[j+"."+k]
    return results


def bootstrap(v,t,draws=DRAWS):
    a,h0=arrays(v,t)
    point=estimates(a,h0)
    base=d.estimate(*d.arrays(v,t))
    for k in m.TESTS:
        for item in ("a","ab","direct","b"):
            test=k+"."+item
            check(np.isclose(base[test],point["plant."+test]),"transport replay")
    sample=[b.resampler(pd.factorize(u[FAM])[0]) for u in (v,t)]
    rng=np.random.default_rng(SEED)
    mat=np.empty((draws,len(point)))
    for j in range(draws):
        i,k=[draw(rng) for draw in sample]
        mat[j]=list(estimates([u[i] for u in a],[u[k] for u in h0]).values())
    return b.summary(point,mat)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=d.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(d.__file__)),"transport method")
    v,t=prepare()
    metrics=tracking(v,t)
    for k,r in metrics.items():
        if "r" in r:
            print("MEASURE",k,r["n"],*(round(r[key],5) for key in ("r","partial","r2","slope","sd_x","sd_y")))
    stats=bootstrap(v,t)
    for k,r in stats.items():
        if k.endswith((".ab",".ab_upf",".stool",".follow.smin",".follow.condition",
                       ".follow.proxy_a",".follow.target_a",".follow.a")):
            print(k,round(r["value"],6),np.round(r["limits"],6),r["positive"])
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),order_code=sha(Path(h.__file__)),
                    foods=sha(f.OUT/"estimates.json"),stats=stats,metrics=metrics,seed=SEED,
                    units=UNITS.tolist(),draws=DRAWS))
    print("SERUM CALIBRATION VERIFIED",sha(dest))


if __name__=="__main__":
    main()
