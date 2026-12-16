"""Separate DXA selection from adjustment in exactly the same people.

Report support for the calendar of an earlier DXA. Compare levels in groups
with and without such a scan and after requiring visit-2 labels. For paired
scans partition the algebraic change in a*b between a and b, using the same
fixed scales, clipping limits and families throughout. No missing scans are
imputed. Regression attenuation is not a causal decomposition.
    python -B profiles/fiber_coverage.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_forward as f
import fiber_partition as p
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from scipy.stats import t as student
from paths import clipped, zscore, many, orthogonal, family_test, adjusted

OUT=WORK/"fiber_coverage"
Y=("log_ratio","log_size","pctfat")
COHORT=("all","visit2","two_year","missing","paired","visit2_missing","visit2_paired")
REF=("stool","diary")
DIFF=("added_scan","from_a","from_b","change")
SPLIT=("all_dates","visit2_dates")


def precision(value,u,g):
    se=float(np.linalg.norm(u))
    check(se>0,"group variation")
    return dict(value=float(value),se=se,p=float(2*student.sf(abs(value)/se,g-1)),
                ci=[float(value+i*1.96*se) for i in (-1,1)])


def effects(c,x,m,y,g,levels):
    """Family derivatives on fixed scales with explicit slots for absent families."""
    local,ids=pd.factorize(g)
    q=orthogonal(c)
    v=np.column_stack([x,m,y])
    v-=q@(q.T@v)
    w,z,v=v[:,0],v[:,1],v[:,2:]
    a=w@z/(w@w)
    e=z-w*a
    b=e@v/(e@e)
    error=v-w[:,None]*(w@v)/(w@w)-e[:,None]*b
    _,_,u=family_test(a,(w*e/(w@w))[:,None],local,len(ids),q.shape[1]+1)
    _,_,r=family_test(b,e[:,None]*error/(e@e),local,len(ids),q.shape[1]+2)
    t=many(q,x,m,y,local)
    check(np.allclose(a*b,t["ab"]) and np.allclose(np.linalg.norm(u*b+r*a,axis=0),t["sab"]),
          "product replay")
    da=np.zeros((levels,1))
    db=np.zeros((levels,len(b)))
    da[ids],db[ids]=u,r
    return np.full_like(b,a),b,da,db,t["joint"]


def contrast(left,right):
    a,b,u,v,_=left
    x,y,r,t,_=right
    dif=a*b-x*y
    inf=u*b+v*a-r*y-t*x
    first=(a-x)*(b+y)/2
    second=(a+x)*(b-y)/2
    df=((u-r)*(b+y)+(a-x)*(v+t))/2
    ds=((u+r)*(b-y)+(a+x)*(v-t))/2
    check(np.allclose(first+second,dif) and np.allclose(df+ds,inf),"decomposition")
    return [(dif,inf),(first,df),(second,ds)]


def overlap(flag,period):
    q=pd.Series(flag).groupby(np.asarray(period),observed=True).transform("mean").to_numpy()
    g=np.asarray(flag,bool)
    weights=np.where(g,1.-q,q)
    positive=(q>=.1)&(q<=.9)
    out=[]
    for mask in (g,~g):
        w=weights[mask]
        out.append(dict(n=int(mask.sum()),common=int((mask&positive).sum()),
                        effective=float(w.sum()**2/(w@w)) if (w@w)>0 else 0.))
    return out


def summarize(fit):
    a,b,u,v,joint=fit
    return {key:dict(a=float(a[j]),b=float(b[j]),value=float(a[j]*b[j]),
                     se=float(np.linalg.norm(u[:,0]*b[j]+v[:,j]*a[j])),p=float(joint[j]))
            for j,key in enumerate(Y)}


def difference(pair,nf):
    a,u=pair
    return {key:precision(a[j],u[:,j],nf) for j,key in enumerate(Y)}


def evaluate(d,cal):
    keep=p.support(d,cal)
    t=d.loc[keep]
    z=cal["fatmass"].loc[t.index]
    old=p.support(d,cal,"stool").loc[t.index]
    wave=t.wave2_fatmass_date.eq(z.later_date)
    for k in p.MEASURES:
        wave &= t["wave2_"+k+"_date"].eq(z.later_date)&t["wave2_"+k].eq(cal[k].loc[t.index,"later"])
    gap=(z.later_date-t.gut_date).dt.days
    labels=(keep.loc[t.index],wave,wave&gap.between(540,900),~old,old,wave&~old,wave&old)
    groups=dict(zip(COHORT,labels,strict=True))
    x,m=zscore(clipped(t[["fiber","m_fwd"]].to_numpy(float))).T
    g,ids=pd.factorize(t[FAM])
    nf=len(ids)
    page,scale,_=p.inputs(t,cal,"")
    ii=[p.Y.index(k) for k in Y]
    c,y=page["full"]
    y=((y-y.mean(0))/scale)[:,ii]
    rows={}
    fitted={}
    for label,yes in groups.items():
        a=yes.to_numpy(bool)
        fitted[label]=effects(c[a],x[a],m[a],y[a],g[a],nf)
        rows[label]=dict(n=int(a.sum()),families=int(np.unique(g[a]).size),
                         results=summarize(fitted[label]))
    gap_tests={}
    for prefix,lab in zip(("","visit2_"),SPLIT,strict=True):
        pairs=contrast(fitted[prefix+"paired"],fitted[prefix+"missing"])
        gap_tests[lab]=difference(pairs[0],nf)
    paired={}
    for ref in REF:
        yes=p.support(d,cal,ref).loc[t.index].to_numpy(bool)
        sub=t.loc[yes]
        data,_,_=p.inputs(sub,cal,ref)
        c0,raw=data["full"]
        c1,_=data["past_dxa"]
        _,delta=data["change"]
        def model(design,outcome):
            return effects(design,x[yes],m[yes],((outcome-outcome.mean(0))/scale)[:,ii],g[yes],nf)
        pre=model(c0,raw-delta)
        base=model(c0,raw)
        end=model(c1,raw)
        pairs=contrast(base,end)+[contrast(base,pre)[0]]
        shift=model(c0,delta)
        check(np.allclose(pairs[-1][0],shift[0]*shift[1]),"time identity")
        paired[ref]=dict(n=len(sub),prior=summarize(pre),before=summarize(base),after=summarize(end),
                         diff={k:difference(v,nf) for k,v in zip(DIFF,pairs,strict=True)})
    tests=[v for row in rows.values() for v in row["results"].values()]
    tests.extend(v for w in gap_tests.values() for v in w.values())
    for row in paired.values():
        for k in ("prior","before","after"):
            tests.extend(row[k].values())
        tests.extend(v for tab in row["diff"].values() for v in tab.values())
    for w,h in zip(tests,adjusted([v["p"] for v in tests]),strict=True):
        w["holm"]=float(h)
    aligned=overlap(old.to_numpy(),t["first"].dt.to_period("M"))
    return dict(cohorts=rows,contrasts=gap_tests,paired=paired,overlap=aligned,planned=len(tests))


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=p.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(p.__file__)),"partition")
    d,cal,*_=f.input_data()
    result=evaluate(d,cal)
    print("MONTH SUPPORT",result["overlap"],"tests",result["planned"])
    def show(name,row):
        print(name," ".join("%+.4f/%.3g"%(v["value"],v["holm"]) for v in row.values()))
    for label,row in result["cohorts"].items():
        show(label+" "+str(row["n"]),row["results"])
    for k,row in result["contrasts"].items():
        show("gap "+k,row)
    for k,row in result["paired"].items():
        for nm in ("prior","before","after"):
            show(k+" "+nm,row[nm])
            v=row[nm]["log_ratio"]
            print("a b",round(v["a"],5),round(v["b"],5))
        for nm,tab in row["diff"].items():
            show(k+" "+nm,tab)
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),**result))
    print("COVERAGE VERIFIED",sha(dest))


if __name__=="__main__":
    main()
