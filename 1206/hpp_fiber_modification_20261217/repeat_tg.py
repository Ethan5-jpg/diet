"""Track the interaction over two different subsequent clinical TG draws.

Compare the same people in the same units, keeping controls identical.
Subtract the two outcomes and the two coefficients as an identity check.
Report this conditional-on-return sample apart from all first draws.
Repeat measurement can be related to existing dyslipidemia or care.
"""
import study_io as io
import diary_tg as dg
import tg_times as tt
import panels as pa
import interaction_stats as st
import dxa_timing as dt
import numpy as np
import pandas as pd
from inventory import FAM,check
from schedule_check import count

DRAWS=19999
SEED=81354


def series(c,x,h,y,g):
    prior,first,last=y.T
    rows={}
    for key,design in (("levels",c),("baseline",np.c_[c,prior])):
        for name,z in (("first",first),("last",last),("difference",last-first)):
            rows[key+"."+name]=st.product(design,x,h,z,g,draws=DRAWS,seed=SEED)
        check(np.isclose(rows[key+".difference"]["beta"],
                         rows[key+".last"]["beta"]-rows[key+".first"]["beta"]),"repeated contrast")
    for k,z in (("prior",prior),("change_first",first-prior),("change_last",last-prior)):
        rows[k]=st.product(c,x,h,z,g,draws=DRAWS,seed=SEED)
    return rows


def subset(t,w,tab,mask):
    v=t.loc[mask]
    z=w.loc[mask]
    u=tab.loc[mask]
    check(z.later_date.lt(u.end).all(),"different days")
    y=np.log(np.c_[z.stool,z.later,u["last"]].astype(float))
    clipped=np.clip(y,*np.quantile(y,[.01,.99]))
    g,ids=pd.factorize(v[FAM])
    x,h=io.dosage(v[["fiber","gut_shannon"]].to_numpy(float)).T
    c=pa.p.terms(v,z,"stool")[2]
    delay=(u.end-u.day).dt.days.to_numpy(float)/365.25
    rows={}
    for name,mat,ctrl in (("primary",clipped,np.c_[c,delay]),("raw",y,np.c_[c,delay]),
                          ("limited",clipped,np.c_[pa.f.covariates(v,z,"stool"),delay])):
        target=(mat-mat.mean(0))/mat[:,1].std(ddof=1)
        result=series(ctrl,x,h,target,g)
        rows.update({name+"."+k:q for k,q in result.items()})
    days=[float((day-v.gut_date).dt.days.median()) for day in (u.day,u.end)]
    return dict(n=len(v),nf=len(ids),days=days,median_interval=float((u.end-u.day).dt.days.median()),
                prior_before=count(z.stool_date.lt(v["first"])),
                repeat_r=float(np.corrcoef(y[:,1:].T)[0,1]),rows=rows)


def main():
    io.preflight()
    prior=io.result("tg_times")
    d,cal,*_=pa.f.input_data()
    z=cal["tg"]
    use=dg.eligible(d,z,"stool",True)
    t=d.loc[use]
    w=z.loc[use]
    clinical=pa.f.fc.read_clinical(t,"blood")[0]
    tab=tt.multiple(t,pa.f.fc.daily(clinical,pa.f.fc.LAB[:4]+pa.f.fc.LAB[6:]))
    again=tab.n.ge(2)
    check(again.sum()==prior["meta"]["repeated"],"replication roster")
    out=subset(t,w,tab,again)
    x,h=io.dosage(t[["fiber","gut_shannon"]].to_numpy(float)).T
    g=pd.factorize(t[FAM])[0]
    base=pa.p.terms(t,w,"stool")[2]
    y0,y1=pa.f.measures(w,"tg","stool").T
    gaps={}
    for key,test in (("repeat",again),("held",t.role.isin(io.s.EVAL)),("long",t.days.ge(6))):
        if min(t.loc[test,FAM].nunique(),t.loc[~test,FAM].nunique())<100:
            continue
        for stage,design,y in (("prior",base,y0),("first",base,y1),("change",base,y1-y0),
                               ("conditioned",np.c_[base,y0],y1)):
            gaps[key+"."+stage]=dt.split_test(design,x,h,y,g,test.to_numpy(bool))
    tests=list(out["rows"].values())+[v["contrast"] for v in gaps.values()]
    hits=int(st.correct(tests,"holm"))
    print("CLOCK",out["n"],out["nf"],out["prior_before"],out["days"],out["median_interval"],out["repeat_r"])
    print("GRID",len(tests),hits)
    for k,r in out["rows"].items():
        if k.startswith("primary") or k.endswith("difference"):
            print(k,*[round(x,6) for x in (r["beta"],*r["ci"],r["p"],r["score_p"],r["holm"])])
    for k,r in gaps.items():
        print(k,*[round(v,6) for v in (r["in"]["beta"],r["out"]["beta"],r["contrast"]["p"],r["contrast"]["holm"])])
    io.save(__file__,dict(draws=DRAWS,seed=SEED,paired=out,contrasts=gaps,tests=len(tests),hits=hits),
            ["tg_times.py","stable_cv.py","predict_follow.py","locked_cv.py","lysope_detail.py",
             "diary_tg.py","panels.py","dxa_timing.py","schedule_check.py","interaction_stats.py"],["tg_times"])


if __name__=="__main__":
    main()
