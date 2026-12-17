"""Separate central from peripheral fat and compare stools flanking DXA.

Use a common scale for nested timing groups, retain identical dates for
both regional masses, and split log(android/gynoid) without clipping to
test the subtraction identity. The primary regional sensitivity uses the
same clipped log ratio as the exploratory scan. Post-DXA stool results
are timing diagnostics only.
"""
import study_io as io
import panels as pa
import interaction_stats as st
import dxa_timing as dt
import lysope_specificity as sp
import numpy as np
import pandas as pd
from inventory import FAM,check
from transfer import second


def raw(t,cal,k,ref):
    days=[ref,"later"] if ref else ["later"]
    frame=cal[k].loc[t.index]
    for label in days:
        check(frame[label+"_date"].eq(cal["fatmass"].loc[t.index,label+"_date"]).all(),"same DXA")
    z=frame[days].to_numpy(float)
    check((z>0).all(),"regional values")
    return np.log(z)


def joint(c,x,z,g,y0,y1):
    out={}
    for name,r in (("before",y0),("after",y1),("difference",y1-y0)):
        out[name]=st.product(c,x,z,r,g)
    check(np.isclose(out["difference"]["beta"],out["after"]["beta"]-out["before"]["beta"]),
          "subtraction")
    return out


def evaluate(d,cal,taxa,ref,original):
    a,t,*_=pa.dxa(d,cal,ref)
    base=cal["fatmass"].loc[t.index]
    r=raw(t,cal,"ag",ref)
    android=raw(t,cal,"android",ref)
    gynoid=raw(t,cal,"gynoid",ref)
    check(np.allclose(r,android-gynoid),"raw regional identity")
    z=np.clip(r,*np.quantile(r,[.01,.99]))
    sd=z[:,-1].std(ddof=1)
    y=(z-z.mean(0))/sd
    x,_,h,_=io.dosage(a.raw).T
    c=a.controls["full"]
    g=a.groups
    phases={"follow":(c,y[:,-1])}
    if ref:
        phases.update(prior=(c,y[:,0]),change=(c,y[:,1]-y[:,0]),conditioned=(np.c_[c,y[:,0]],y[:,1]))
    after=(t.r_gap.ge(365)&t.r_gut_date.gt(base.later_date)).to_numpy()
    sec=second(t.loc[after],taxa)
    h2=io.dosage(io.gut_axes(sec,taxa,np.zeros(len(sec)))[:,1])
    h1=io.dosage(a.raw[after,2])
    x1=io.dosage(a.raw[after,0])
    clusters=pd.factorize(g[after])[0]
    controls=dt.dates(t,cal,ref)
    rows={}
    sub=pa.p.support(d,cal,"diary").reindex(t.index).to_numpy()
    for key,(design,resp) in phases.items():
        main=st.product(design,x,h,resp,g,draws=19999)
        old=next(w for w in original[a.label+".full"]["rows"]
                 if w["trait"]=="ag" and w["phase"]==key and w["marker"]=="shannon")
        check(np.isclose(main["beta"],old["beta"]) and np.isclose(main["p"],old["p"]),"region replay")
        alt=st.product(np.c_[design,controls],x,h,resp,g)
        host=io.dosage(t[["base_bmi","age_calendar_years","sex_code"]].to_numpy(float))
        robust=st.product(np.c_[design,host*x[:,None],host*h[:,None],x*x,h*h],x,h,resp,g)
        swapped=sp.compare(design[after],x1,h1,x1,h2,resp[after],clusters)
        row=dict(main=main,dates=alt,host_curve=robust,swap=swapped,
                 deletion=dt.deletions(design,x,h,resp,g),
                 pct5=float(100*np.expm1(main["beta"]*sd*5/io.clipped(a.raw[:,0]).std(ddof=1))))
        if ref=="stool":
            row["timing"]=dt.split_test(design,x,h,resp,g,sub)
        rows[key]=row
    parts={}
    if ref:
        for label,v in (("android",android),("gynoid",gynoid),("ratio",r)):
            parts[label]=joint(c,x,h,g,v[:,0],v[:,1])
        for key in parts["ratio"]:
            check(np.isclose(parts["ratio"][key]["beta"],parts["android"][key]["beta"]-
                             parts["gynoid"][key]["beta"]),"log subtraction")
        past=np.c_[c,android[:,0],gynoid[:,0]]
        rows["conditioned"]["separate_prior"]=st.product(past,x,h,y[:,1],g)
    return dict(n=len(t),nf=a.nf,swapped=int(after.sum()),sd=float(sd),r=float(np.corrcoef(h1,h2)[0,1]),
                lag=float((t.r_gut_date-base.later_date)[after].dt.days.median()),parts=parts,rows=rows)


def main():
    io.preflight()
    original=io.result("phenotype_scan")["results"]
    d,cal,*_=pa.f.input_data()
    _,taxa=io.s.abundance(d)
    out={}
    alltests=[]
    for ref in ("","stool","diary"):
        out[ref or "later"]=v=evaluate(d,cal,taxa,ref,original)
        print("PANEL",ref or "later",v["n"],v["swapped"],round(v["r"],4),v["lag"])
        for key,r in v["rows"].items():
            print(key,*[round(r[k]["beta"],5) for k in ("main","dates","host_curve")],
                  "drop",round(r["deletion"]["min"],5),round(r["deletion"]["max"],5),
                  "pct",round(r["pct5"],4),"swap",
                  *[round(r["swap"][k]["beta"],5) for k in ("first","second","gap")],
                  round(r["swap"]["gap"]["p"],6))
            alltests.extend([r[k] for k in ("main","dates","host_curve","separate_prior") if k in r])
            alltests.extend(r["swap"].values())
            if "timing" in r:
                z=r["timing"]
                print("split",key,z["in"]["beta"],z["out"]["beta"],z["contrast"]["p"])
                alltests.append(z["contrast"])
        for key,r in v["parts"].items():
            alltests.extend(r.values())
            print(key,r["difference"]["beta"],r["difference"]["p"])
    hits=int(st.correct(alltests,"holm"))
    print("HOLM",len(alltests),hits)
    io.save(__file__,dict(panels=out,tests=len(alltests),hits=hits),
            ["panels.py","interaction_stats.py","dxa_timing.py","lysope_specificity.py","lysope_detail.py"],
            ["phenotype_scan"])


if __name__=="__main__":
    main()
