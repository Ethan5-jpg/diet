"""Distinguish vegetable quantity, short-term variation and dietary history.

Standardize amount-related variability by a log scale or flexible adjustment
for the midpoint of both visits. Independently, test the baseline question
on weekly variation as an alternative explanation for the serum PE result.
"""
import pe_core as p
import pe_stats as st
import pe_magnitude as mag
import pe_expanded as ex
import pe_sizes as sz
import numpy as np
from inventory import PID,FAM,check

WEEK=p.co.WEEKLY


def paired(ref):
    h,q0,q1,p0,p1=ex.pool()
    flags=ex.subsets(q0,q1,p0,p1)
    ok=flags["past"]
    t=h.loc[ok]
    q=mag.daily(t)
    m=mag.measurements(q,t)
    v=[]
    for stage in (p.co.FIRST,p.co.AWAY):
        a=q.loc[q.research_stage.eq(stage)].groupby(PID).veg.agg(["mean","std"]).reindex(t.index)
        v.append(a.to_numpy())
    first,second=v
    mid=(first[:,0]+second[:,0])/2.
    check(np.allclose(second[:,0]-first[:,0],m["delta"][:,1]),"quantity")
    shift=np.abs(np.log1p(second[:,0])-np.log1p(first[:,0]))
    sc=(first[:,1]/(1.+first[:,0])+second[:,1]/(1.+second[:,0]))/2.
    gaps=(p1["first"]-p0["first"]).dt.days.loc[ok]
    c=np.c_[np.ones(len(t)),t.age_calendar_years,t.sex_code,gaps/365.25,
            p0.loc[ok,"days"],p1.loc[ok,"days"]]
    rows={}
    for tag,form in (("past",q0),("new",q1)):
        use=flags[tag].loc[ok].to_numpy()
        d=form.loc[t.index,p.co.STABLE].ne(0).to_numpy(float)[use]
        g=p.groups(t.loc[use,FAM])
        adj=np.c_[c,mid,mid**2]
        targets=dict(delta=(shift,c),daily_scaled=(sc,c),intake=(mid,c),
            absolute=(m["magnitude"][:,1],adj),equal_days=(m["three"][:,1],adj),
            daily=(m["daily"][:,1],adj),corrected=(m["corrected"][:,1],adj),
            equal_unadjusted=(m["three"][:,1],c))
        for name,(target,control) in targets.items():
            item=st.test(control[use],d,target[use],g)[0]
            if name=="equal_unadjusted":
                check(np.isclose(item["beta"],ref["rows"][tag+".veg.three"]["beta"]),"same resampling")
            rows[tag+"."+name]=item
    p.st.correct(list(rows.values()),"holm")
    return rows


def weekly(c,x,d,z,y,w,g):
    a=st.single(c,x,d,z,y,g)[0]["gap"]
    b=st.single(c,x,w,z,y,g)[0]["gap"]
    mat=np.c_[c,x,z,x*z,d,w,x*d,x*w,z*d,z*w]
    coef,u,*_=p.st.fit(mat,np.c_[x*z*d,x*z*w],y,g)
    return dict(history=a,weekly=b,history_adjusted=p.st.interval(coef[0],u[:,0]),
               weekly_adjusted=p.st.interval(coef[1],u[:,1]))


def pe(r):
    f=r.t[WEEK]
    ok=f.isin([1,2,3,4]).to_numpy()
    w=f.to_numpy(float)
    rows={}
    tests=[]
    for key,(a,points) in sz.diets(r).items():
        take=ok&np.isfinite(a)
        g=p.groups(r.g[take])
        d=r.d[take]
        y=p.scaled(r.y[take])
        z=p.io.dosage(r.a.raw[r.sel][take,3])
        x=p.io.dosage(np.log1p(a[take]) if key=="cooked" else a[take])
        for label,v in (("ordinal",p.zscore(w[take])),("any",(w[take]>1).astype(float))):
            if label=="any" and min(v.sum(),len(d)-v.sum())<15:
                continue
            for clock in ("change","conditioned"):
                c=p.precov(r.c[take],d,y,clock)
                h=weekly(c,x,d,z,p.series(y)[clock],v,g)
                tests.extend(h.values())
                rows[".".join([key,label,clock])]=dict(n=len(d),**h)
    p.st.correct(tests,"holm")
    return rows


def main():
    p.prepare()
    ref=p.result("pe_magnitude")
    p.result("pe_sizes")
    info=p.pd.read_csv(p.META,dtype=str).set_index("tabular_field_name").loc[WEEK]
    check(info.iloc[-1]=="100401" and "week to week" in info.description_string,"weekly coding")
    a=paired(ref)
    for k,v in a.items():
        print("DIARY",k,p.nums(v["beta"],*v["ci"],v["p"],v["holm"]),flush=True)
    b=pe(p.cohort())
    for k,v in b.items():
        print("PE",k,v["n"],*[p.nums(v[tag]["beta"],v[tag]["p"],v[tag]["holm"])
              for tag in ("history","weekly","history_adjusted","weekly_adjusted")])
    p.write(__file__,dict(diary=a,weekly=b),["pe_magnitude","pe_sizes"])


if __name__=="__main__":
    main()
