"""Disentangle later intake, baseline intake and change in the DXA triad.

Follow-up of the strongest uncorrected findings in after_stool.py. Compare
the same people and the same scales. The average/contrast parametrization
is an exact re-expression when both periods and interactions are included.
Validate proxy change separately. A diary after the outcome is never used
in an outcome model. Exploratory and restricted to the first-stool cohort.
"""
import study_io as io
import after_stool as a
import dxa_timing as dt
import interaction_stats as st
import panels as pa
import numpy as np
import pandas as pd
from inventory import FAM, check
from paths import orthogonal, zscore, clipped

SEED=441863


def clocks(x0,x1,z,c,y,g):
    """Effect on a change in X at fixed mean X, and first and second slopes."""
    avg,delta=(x0+x1)/2,x1-x0
    b,u,*_=st.fit(c,np.c_[x0,x1,z,x0*z,x1*z],y,g)
    r=st.product(np.c_[c,avg,avg*z],delta,z,y,g,draws=9999,seed=SEED)
    check(np.isclose((b[4]-b[3])/2,r["beta"]) and
          np.isclose(.5*np.linalg.norm(u[:,4]-u[:,3]),r["se"]),"reparameterization")
    return dict(first=st.interval(b[3],u[:,3]),last=st.interval(b[4],u[:,4]),
                between=st.interval(b[3]+b[4],u[:,3]+u[:,4]),within=r,
                joint=st.wald(b[3:],u[:,3:]))


def recheck(c,x,z,y,g):
    r=st.product(c,x,z,y,g,draws=9999,seed=SEED)
    q=orthogonal(np.c_[c,x,z])
    d=x*z-q@(q.T@(x*z))
    info=np.bincount(g,weights=d*d)/(d@d)
    r.update(vif=float(np.var(x*z)/np.var(d)),effective_design_families=float(1./(info@info)),
             max_family_information=float(info.max()),deletion=dt.deletions(c,x,z,y,g))
    return r


def roster():
    t,family,q2=a.population()
    cal=a.calendar(t)
    coverage,any_ok=a.audit(t,cal)
    original=io.result("after_stool")
    v,info=a.train(t.loc[any_ok],family,q2)
    check(coverage==original["coverage"] and info["gut"]==original["info"]["gut"],"roster")
    s=cal["fat_lean"].loc[v.index]
    keep=a.ordered(v.gut_date,v.q2,v.q2,s.later_date)&s.stool_date.notna()&v.x1.notna()
    u=v.loc[keep].copy()
    z=s.loc[keep]
    check(len(u)==original["rows"]["fat_lean.survey.past_food.change.three"]["n"],"paired")
    u["y1"]=z.later_date
    d=io.s.joined()
    q,tr,_=a.ex.calibration(d,v,family)
    recipes=a.ex.models(d,q,tr)
    q0=a.co.survey(u)
    q1=q2.loc[u.index]
    predictions={k:np.column_stack([a.ex.predict(f,r) for f in (q0,q1)]) for k,r in recipes.items()}
    check(np.allclose(predictions["predicted"],u[["x1","x2"]]),"paired survey")
    u["allfood"]=q0.nfood.eq(6)&q1.nfood.eq(6)
    u["qfirst"]=q0.question.lt(z.stool_date)
    return u,cal,predictions,original


def assess(t,cal,preds,original):
    g=pd.factorize(t[FAM])[0]
    y=pa.f.measures(cal["fat_lean"].loc[t.index],"fat_lean","stool")
    c=np.c_[pa.sf.covariates(t),(t.y1-t.q2).dt.days/30]
    raw=preds["predicted"]
    x0,x1=io.dosage(raw).T
    z=io.dosage(t.three.to_numpy(float))
    u=clipped(raw)
    sd=float(u.std(axis=0,ddof=1)[1])
    early=(u[:,0]-u[:,0].mean())/sd
    first=a.ex.diary(t,a.co.FIRST)
    proxy=t.x2-t.x1
    # Validation only. Require the first diary window to precede the stool.
    actual=(t.fiber2-first.fiber).where(first["last"].lt(t.gut_date))
    count=a.count(np.isclose(raw[:,0],raw[:,1]))
    meta=dict(n=len(t),nf=int(g.max())+1,r=float(np.corrcoef(raw.T)[0,1]),identical=count,
              sd=sd,sd_delta=float(proxy.std()),proxy_change=a.ex.metrics(t,proxy,actual),
              q_before_dxa0=a.count(t.qfirst),median_lag=float((t.y1-t.q2).dt.days.median()))
    out={}
    for clock,response,design in [("prior",y[:,0],c),("follow",y[:,1],c),
                                  ("change",y[:,1]-y[:,0],c),("conditioned",y[:,1],np.c_[c,y[:,0]])]:
        history=np.c_[design,x0,x0*z]
        core=recheck(history,x1,z,response,g)
        if clock in ("change","conditioned"):
            ref=original["rows"]["fat_lean.survey.past_food."+clock+".three"]
            check(np.isclose(core["beta"],ref["beta"]) and np.isclose(core["p"],ref["p"]),"main replay")
        row=dict(match=st.product(design,x1,z,response,g),prior_only=st.product(np.c_[design,x0],x1,z,response,g),
                 past_food=core,**clocks(early,x1,z,design,response,g))
        check(np.isclose(core["beta"],row["last"]["beta"]),"late interaction")
        out[clock]=row
    st.check_clock({k:r["past_food"] for k,r in out.items()})
    probes={}
    for name,val in preds.items():
        aa,bb=io.dosage(val).T
        probes["exposure."+name]=recheck(np.c_[c,aa,aa*z],bb,z,y[:,1]-y[:,0],g)
    for label,flag in dict(day7=(t.y1-t.q2).dt.days.ge(7),complete=t.allfood,first=t.qfirst,
                           size=t[pa.risk.SIZE].notna().all(axis=1)).items():
        if t.loc[flag,FAM].nunique()<60:
            continue
        j=flag.to_numpy(bool)
        w=np.c_[c,x0,x0*z][j]
        if label=="size":
            w=np.c_[w,io.dosage(t.loc[flag,pa.risk.SIZE]),pa.risk.habits(t.loc[flag])]
        r=recheck(w,x1[j],z[j],(y[:,1]-y[:,0])[j],pd.factorize(g[j])[0])
        probes["sample."+label]=dict(n=int(j.sum()),**r)
    probes["shape"]=recheck(np.c_[c,x0,x0*z,x0*x0,x1*x1,z*z],x1,z,y[:,1]-y[:,0],g)
    probes["unclipped"]=recheck(np.c_[c,zscore(raw)[:,0],zscore(raw)[:,0]*z],zscore(raw)[:,1],
                                z,y[:,1]-y[:,0],g)
    # Additional temporal specificity: residual change independent of mean X.
    delta=zscore(u[:,1]-u[:,0])
    probes["delta_only"]=recheck(c,delta,z,y[:,1]-y[:,0],g)
    probes["delta_at_mean"]=recheck(np.c_[c,u.mean(1),u.mean(1)*z],delta,z,y[:,1]-y[:,0],g)
    traits={}
    for k in a.TARGETS[:7]:
        w=cal[k].loc[t.index]
        sel=(w.later_date.eq(t.y1)&w.stool_date.eq(cal["fat_lean"].loc[t.index,"stool_date"])).to_numpy()
        if len(np.unique(g[sel]))<60:
            continue
        ys=pa.f.measures(w.loc[sel],k,"stool")
        traits[k]=dict(n=int(sel.sum()),**st.product(np.c_[c,x0,x0*z][sel],x1[sel],z[sel],
                                                      ys[:,1]-ys[:,0],pd.factorize(g[sel])[0]))
    grid=[r for row in out.values() for r in row.values()]+list(probes.values())+list(traits.values())
    hits=int(st.correct(grid,"holm"))
    return dict(meta=meta,times=out,probes=probes,traits=traits,tests=len(grid),hits=hits)


def main():
    io.preflight()
    r=assess(*roster())
    print("TRAJECTORY",r["meta"])
    for clock,row in r["times"].items():
        print(clock,*[round(row[k]["beta"],5) for k in
                      ("match","prior_only","past_food","first","between","within")],
              "within_p",round(row["within"]["p"],6))
        v=row["past_food"]
        print("family",round(v["score_p"],5),round(v["vif"],3),round(v["effective_design_families"],2),
              round(v["max_family_information"],4),v["deletion"])
    for group in ("probes","traits"):
        for k,v in r[group].items():
            print(k,v.get("n",r["meta"]["n"]),*[round(v[j],6) for j in ("beta","p","holm")])
    print("HOLM",r["hits"],r["tests"])
    io.save(__file__,r,["panels.py","interaction_stats.py","after_stool.py","dxa_timing.py",
                        "schedule_check.py"],["after_stool"])


if __name__=="__main__":
    main()
