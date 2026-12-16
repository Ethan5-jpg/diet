"""Two stool collections and two phenotype visits, with a fixed microbial score.

Estimate separate standardized cross-lagged coefficients in one paired sample.
Both models include baseline fiber, baseline microbiome, earlier phenotype
and the same covariates. Require phenotype 2 before stool 2 and after stool 1.
The paired difference does not identify a causal direction. Positive signs
have their native orientation. Confidence intervals condition on the fit
of the microbial score and on the winsorization limits.
    python -B profiles/fiber_lag.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_forward as f
import fiber_calendar as fc
import numpy as np
import pandas as pd
from scipy.stats import t as student
from inventory import WORK, FAM, check, sha, write
from paths import adjusted, clipped, zscore, orthogonal, grouped, many
from scores import apply_score
from transfer import second

OUT=WORK/"fiber_lag"
KEYS=("fatmass","pctfat","vat","android","lean","ag","waist","hip","whr","bmi",
      "weight","height","tg","hdl","glu","sos","attenuation","pulse","sleep_hr","ecg_hr")
CONDITIONS=("stool","diary","two_diaries")


def coefficient(c,x,y):
    """Standardized beta and derivative with respect to row weights."""
    q=orthogonal(c)
    r=x-q@(q.T@x)
    den=r@r
    check(den>1.e-10,"no independent variation")
    beta=r@y/den
    e=y-q@(q.T@y)-beta*r
    influence=r*e/den+.5*beta*(x*x-y*y)/(len(x)-1)
    check(abs(influence.sum())<1.e-7,"influence centering")
    return beta,influence


def test(b,u,g,k):
    n=len(g)
    nf=int(g.max()+1)
    fac=(n-1)/(n-k)*nf/(nf-1)
    v=grouped(u[:,None],g,nf)
    se=float(np.sqrt(fac*np.sum(v*v)))
    check(se>1.e-10,"zero group variance")
    return dict(value=float(b),se=se,p=float(2*student.sf(abs(b)/se,nf-1)),
                ci=[float(b+j*1.96*se) for j in (-1,1)])


def cross(c,raw,g):
    x,m0,m1,y0,y1=zscore(clipped(raw)).T
    q=orthogonal(np.column_stack([c,x]))
    a,u=coefficient(np.column_stack([q,y0]),m0,y1)
    b,v=coefficient(np.column_stack([q,m0]),y0,m1)
    k=q.shape[1]+2
    out={key:test(t,w,g,k) for key,t,w in [("m_y",a,u),("y_m",b,v),
            ("minus",a-b,u-v),("plus",a+b,u+v)]}
    out["gap"]=float(abs(a)-abs(b))
    out["p_gap"]=max(out["minus"]["p"],out["plus"]["p"])
    q0=orthogonal(np.column_stack([c,y0]))
    effect=many(q0,x,m0,y1,g)
    check(np.isclose(a,effect["b"][0]),"lag replay")
    out["ab"]={k:float(np.ravel(effect[k])[0]) for k in ("a","b","ab","sab","joint")}
    out["correlations"]=[float(np.corrcoef(l,r)[0,1]) for l,r in [(m0,m1),(y0,y1)]]
    return out


def admissible(d,z,condition):
    ref="stool" if condition=="stool" else "diary"
    ok=(d.m_fwd.notna()&d.m2.notna()&d.r_gap.ge(365)&z[ref].notna()&z.later.notna()
        &z[ref+"_date"].lt(d.gut_date)&d.gut_date.lt(z.later_date)&z.later_date.lt(d.r_gut_date))
    if condition!="stool":
        ok &= z.diary_date.lt(d["first"])
    if condition=="two_diaries":
        ok &= d.r_ordered.eq(True)&z.later_date.lt(d.r_first)
    return ok


def fit(d,z,k,condition):
    ref="stool" if condition=="stool" else "diary"
    valid=admissible(d,z,condition)
    t=d.loc[valid]
    w=z.loc[valid]
    g,units=pd.factorize(t[FAM])
    stat=dict(n=len(t),nf=len(units))
    if len(units)<f.MIN:
        return stat
    cov=f.covariates(t,w,ref)
    c=np.column_stack([cov,(t.r_gut_date-w.later_date).dt.days/365])
    y=w[[ref,"later"]].to_numpy(float)
    if k in f.LOG:
        y=np.log(y)
    raw=np.column_stack([t[["fiber","m_fwd","m2"]].to_numpy(float),y])
    return dict(**stat,**cross(c,raw,g),days=[float((x-y).dt.days.median()) for x,y in
                [(t.gut_date,w[ref+"_date"]),(w.later_date,t.gut_date),(t.r_gut_date,w.later_date)]])


def repeat(d,ev,spec):
    valid=ev&d.r_gap.ge(365)&d.r_gut_date.notna()
    _,taxa=s.abundance(d)
    last=second(d.loc[valid],taxa)
    scores=apply_score(last,spec)
    out=d.copy()
    out["m2"]=np.nan
    out.loc[valid,"m2"]=scores
    return out


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=f.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(f.__file__)),"forward version")
    d,cal,tr,ev,_,spec=f.input_data()
    d=repeat(d,ev,spec)
    check(not d.loc[tr,"m2"].notna().any(),"repeated training")
    results={w:{k:fit(d,cal[k],k,w) for k in KEYS} for w in CONDITIONS}
    tested=[v for z in results.values() for v in z.values() if "ab" in v]
    size=len(KEYS)*len(CONDITIONS)*4
    ps=[p for v in tested for p in (v["ab"]["joint"],v["m_y"]["p"],v["y_m"]["p"],v["p_gap"])]
    for method in ("holm","bh"):
        for v,q in zip(tested,adjusted(ps,method=method,size=size).reshape(-1,4),strict=True):
            v[method]=q.tolist()
    print("LAG PLANNED",size,"fit",len(ps),"ab m_y y_m gap")
    for w,page in results.items():
        for k,v in page.items():
            if "ab" in v:
                vals=[v["ab"]["ab"],v["m_y"]["value"],v["y_m"]["value"],v["gap"]]
                print(w,k,v["n"]," ".join("%+.4f/%.3g"%(b,h) for b,h in zip(vals,v["holm"])),
                      "q%.4g"%min(v["bh"]))
    OUT.mkdir(mode=0o700)
    path=OUT/"estimates.json"
    write(path,dict(code=sha(Path(__file__)),parent=sha(parent),panels=results,planned=size,fit=len(ps)))
    print("LAG VERIFIED",sha(path))


if __name__=="__main__":
    main()
