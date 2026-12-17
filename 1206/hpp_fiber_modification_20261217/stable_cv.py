"""Audit extrapolation and repeat with stabilized interactions on identical folds.

The exact projection in locked_cv can extrapolate when rare covariate
combinations create near-singular training designs. Keep original outputs
and all labels. This sensitivity analysis shrinks the nuisance projection
and bounds each residualized column at training 1% and 99% quantiles.
The benchmark prediction is unchanged. Add same-person early CGM controls.
"""
import study_io as io
import panels as pa
import predict_follow as pf
import locked_cv as cv
import interaction_stats as st
import serum_comparators as comp
import numpy as np
import pandas as pd
from inventory import FAM, check

RIDGE=.05


def safe(a,train,base,terms,y,prior):
    c=cv.scale(np.column_stack([base,prior]),train,False)
    mu=y[train].mean()
    fitted=mu+c@cv.solve(c,y-mu,train,.01)
    e=y-fitted
    test=~train
    add={}
    cap=0.
    for name,v in terms.items():
        centered=v-v[train].mean(0)
        r=centered-c@cv.solve(c,centered,train,RIDGE)
        z=cv.scale(r,train)
        cap=max(cap,float(np.abs(z[test]).max()))
        add[name]=z[test]@cv.solve(z,e,train,.35)
    add["half"]=.5*add["all"]
    reliability=1. if a.days is None else np.minimum(1.,np.sqrt(a.days[test]/6.))
    add["reliable"]=reliability*.5*(add["legacy"]+add["gut_pc"])
    p=np.column_stack([fitted[test]]+[fitted[test]+add[k] for k in cv.MODELS])
    return p,cap


def diagnostic(train,base,terms,prior):
    c=cv.scale(np.column_stack([base,prior]),train,False)
    proj=np.c_[np.ones(len(c)),c]
    u,d,v=np.linalg.svd(proj[train],full_matrices=False)
    ix=d>1.e-6*d.max()
    M=(proj[~train]@v[ix].T/d[ix])@u[:,ix].T
    z=np.column_stack(list(terms.values()))
    coef=(v[ix].T/d[ix])@(u[:,ix].T@z[train])
    unbounded=cv.scale(z-proj@coef,train,False)
    return dict(condition=float(d.max()/d[ix].min()),max_row_norm=float(np.linalg.norm(M,axis=1).max()),
                maximum=float(np.abs(unbounded[~train]).max()))


def run(a,ref=None):
    storage={k:[[],[],[]] for k in a.outcomes}
    details={k:[] for k in a.outcomes}
    for seed in cv.SEEDS:
        f=cv.folds(a.g,seed)
        preds={k:np.full((len(f),len(cv.MODELS)+1),np.nan) for k in storage}
        for j in range(cv.FOLDS):
            tr=f!=j
            base,blocks=cv.lock(a,tr)
            for k,(y,extra) in a.outcomes.items():
                p,cap=safe(a,tr,base,blocks,y,extra)
                preds[k][~tr]=p
                storage[k][2].append(cv.loss(y[~tr],p)[1].sum(0))
                if k!="change":
                    row=diagnostic(tr,base,blocks,extra)
                    row.update(after=cap)
                    details[k].append(row)
        for k,p in preds.items():
            cost,gain=cv.loss(a.outcomes[k][0],p)
            storage[k][0].append(cost)
            storage[k][1].append(gain)
    out={k:cv.summarize(a.outcomes[k][0],a.g,*map(np.array,val)) for k,val in storage.items()}
    for k,row in out.items():
        if ref is not None:
            check(np.allclose(ref[k]["base_splits"],row["base_splits"]),"additive fit changed")
        z=details[k if k!="change" else "follow"]
        row["diagnostics"]={key:[float(np.median([r[key] for r in z])),max(r[key] for r in z)]
                            for key in z[0]}
    return out


def matched():
    a,t,(_,_,_,parts),ab=pa.serum()
    glucose=comp.glucose(t,parts[-2][("cgm","fiber")])
    # Device and availability adjustments are held equal in this diagnostic.
    use=glucose[["earlier_cgm","earlier_mean","device","frac"]].notna().all(axis=1)
    v=glucose.loc[use]
    u=t.loc[use]
    check(len(v)>80 and v.cgm_end.lt(u.gut_date).all(),"pre-stool glucose")
    host=np.c_[u.age_calendar_years,u.sex_code,u.bmi,u.waist,u.height,
               pa.risk.habits(u),pa.sf.covariates(u)[:,5:],pd.get_dummies(v.device,dtype=float),v.frac]
    empty=np.empty((len(v),0))
    y={"later_serum":(u.serum1.to_numpy(float),empty),"early_mean":(v.earlier_mean.to_numpy(float),empty),
       "early_profile":(v.earlier_cgm.to_numpy(float),empty)}
    yield cv.Data("matched_serum",pd.factorize(u[FAM])[0],host,a.raw[use],ab[use],y)
    d,cal,_,_,mat,_=pa.f.input_data()
    sel=pa.p.support(d,cal,"")&cal["meanCGM"].stool.notna()
    u=d.loc[sel]
    g=cal["meanCGM"].loc[sel]
    z=cal["fatmass"].loc[sel]
    check(len(u)>80 and g.stool_date.lt(u.gut_date).all(),"early CGM")
    host=np.c_[pf.host(u,z,""),pd.get_dummies(g.stool_device,dtype=float)]
    raw=u[["fiber","m_fwd","gut_shannon","panel3"]].to_numpy(float)
    ratio=np.log(z.later.to_numpy(float)/cal["lean"].loc[sel,"later"].to_numpy(float))
    empty=np.empty((len(u),0))
    y={"later_dxa":(ratio,empty),"early_mean":(g.stool.to_numpy(float),empty)}
    yield cv.Data("matched_dxa",pd.factorize(u[FAM])[0],host,raw,mat[sel],y,u.days.to_numpy(float))


def linear(a):
    raw=io.dosage(a.diet_gut)
    c=np.c_[np.ones(len(a.g)),a.host]
    out={}
    for k,(y,_) in a.outcomes.items():
        for j,name in enumerate(io.MARKERS):
            out[k+"."+name]=st.product(c,raw[:,0],raw[:,j+1],io.dosage(y),a.g)
    return out


def main():
    io.preflight()
    ref=io.result("predict_follow")["results"]
    out={}
    rows={}
    from itertools import chain
    for a in chain(pf.series(),matched()):
        print("START",a.label,len(a.g),flush=True)
        out[a.label]=page=run(a,ref.get(a.label))
        for k,r in page.items():
            print(a.label,k,r["n"],*[round(r["rows"][m]["pp"],4) for m in cv.MODELS],
                  "max",*[round(r["diagnostics"][j][1],3) for j in ("maximum","after")],flush=True)
        if a.label.startswith("matched"):
            rows.update({a.label+"."+k:v for k,v in linear(a).items()})
    hits=int(st.correct(list(rows.values()),"holm"))
    print("LINEAR",hits,len(rows))
    for k,v in rows.items():
        print(k,*[round(v[j],5) for j in ("beta","p","holm")])
    io.save(__file__,dict(results=out,matched=rows,ridge=RIDGE),
            ["panels.py","interaction_stats.py","locked_cv.py","predict_follow.py"],["predict_follow"])


if __name__=="__main__":
    main()
