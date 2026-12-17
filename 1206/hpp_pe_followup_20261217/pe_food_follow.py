"""Do actual cooking labels measure the history contrast or the microbes?

Compare both visits and new reports. In a separate, non-training sample
validate cooking labels against questionnaires administered before stool.
The samples for dietary change and calibration can overlap. Neither is a
replication of the PE outcome.
"""
import pe_core as p
import pe_preparation as prep
import pe_expanded as ex
import pe_calibration as cal
import pe_reference as ref
import pe_records as rec
import pe_stats as st
import numpy as np
import pandas as pd
from inventory import PID,FAM,check

CATEGORIES=("hot","salad","unknown","broad","all")


def frames(t,q):
    a=[]
    for j in range(0,len(t),480):
        u=t.iloc[j:j+480]
        d=q.loc[q[PID].isin(u.index)]
        events=prep.events(u,d)
        a.append(prep.table(d,events)[0])
    return pd.concat(a).reindex(t.index)


def history():
    h,q0,q1,p0,p1=ex.pool()
    flags=ex.subsets(q0,q1,p0,p1)
    ok=flags["past"]
    t=h.loc[ok].copy()
    t["gut_date"]=pd.NaT
    q=rec.da.daily(t)
    a,b=[frames(t,q.loc[q.research_stage.eq(stage)]) for stage in (p.co.FIRST,p.co.AWAY)]
    d0=q0.loc[ok,p.co.STABLE].ne(0).to_numpy(float)
    d1=q1.loc[ok,p.co.STABLE].ne(0).to_numpy(float)
    gap=(p1["first"]-p0["first"]).dt.days.loc[ok]
    yr=(p0["first"]-pd.Timestamp("2019-01-01")).dt.days.loc[ok]/365.25
    c=np.c_[np.ones(len(t)),t.age_calendar_years,t.sex_code,gap/365.25,p0.loc[ok,"days"],p1.loc[ok,"days"],
            yr,np.sin(2*np.pi*yr),np.cos(2*np.pi*yr)]
    out={}
    tests=[]
    for tag,z in (("past",d0),("repeated",d1),("new",d1)):
        adj=c if tag!="repeated" else np.c_[c,d0]
        for name in CATEGORIES:
            for measure in prep.METRICS:
                col=name+"_"+measure
                aa,bb=a[col].to_numpy(float),b[col].to_numpy(float)
                use=flags[tag].loc[ok].to_numpy()&np.isfinite(aa+bb)
                x,y,d=aa[use],bb[use],z[use]
                g=p.groups(t.loc[use,FAM])
                if min(d.sum(),len(d)-d.sum())<10:
                    continue
                row=dict(n=len(d),nf=int(g.max()+1),changed=int(d.sum()))
                for i,k in enumerate(("no","yes")):
                    row[k]=[float(v[d==i].mean()) for v in (x,y)]
                for k,v in (("first",x),("last",y),("change",y-x)):
                    row[k]=st.test(adj[use],d,v,g)[0]
                    tests.append(row[k])
                out[tag+"."+col]=row
    p.st.correct(tests,"holm")
    return out


def calibration(v,t):
    a=cal.controls(v)
    d=v.changed.to_numpy(float)
    out={}
    tests=[]
    for name in CATEGORIES:
        for m in prep.METRICS:
            key=name+"_"+m
            use=t[key].notna()&v.cooked.notna()&v.uncooked.notna()
            x,y,z=p.io.dosage(np.c_[v.loc[use,"cooked"],v.loc[use,"uncooked"],t.loc[use,key]]).T
            g=p.groups(v.loc[use,FAM])
            c=np.c_[a[use],d[use]]
            b,u,*_=p.st.fit(c,np.c_[x,y],z,g)
            q=dict(n=len(x),cook_r=float(np.corrcoef(x,z)[0,1]),salad_r=float(np.corrcoef(y,z)[0,1]),
                cook=p.st.interval(b[0],u[:,0]),salad=p.st.interval(b[1],u[:,1]),
                contrast=p.st.interval(b[0]-b[1],u[:,0]-u[:,1]))
            tests.extend(q[k] for k in ("cook","salad","contrast"))
            out[key]=q
    p.st.correct(tests,"holm")
    return out


def first(v,t):
    c=np.c_[cal.controls(v),p.io.dosage(v.PE.to_numpy(float)),v.changed]
    g=p.groups(v[FAM])
    x=p.io.dosage(t[[k+"_fiber" for k in ("hot","salad","unknown")]].to_numpy(float))
    out={}
    tests=[]
    for key in (*p.LABELS,"triad"):
        y=p.io.dosage(v[key].to_numpy(float))
        beta,u,*_=p.st.fit(c,x,y,g)
        for j,part in enumerate(("hot","salad","unknown")):
            sep=st.test(c,x[:,j],y,g)[0]
            adj=p.st.interval(beta[j],u[:,j])
            out[key+"."+part]=dict(marginal=sep,joint=adj)
            tests.extend([sep,adj])
    p.st.correct(tests,"holm")
    return out


def main():
    p.prepare()
    p.result("pe_preparation")
    p.result("pe_expanded")
    p.result("pe_calibration")
    h=history()
    for k,v in h.items():
        print("DIET",k,v["n"],v["changed"],p.nums(*v["no"],*v["yes"]),
              *[p.nums(v[j]["beta"],v[j]["p"],v[j]["holm"]) for j in ("first","last","change")],flush=True)
    r=p.cohort()
    v=ref.panel(r)
    v=v.loc[cal.independent(r,v)].copy()
    q=rec.da.daily(v)
    t=frames(v,q.loc[ref.eligible(v,q)])
    check(len(t)==989 and np.allclose(t.all_fiber,v.log_fiber),"reference totals")
    a=calibration(v,t)
    for k,u in a.items():
        print("FORM",k,u["n"],p.nums(u["cook_r"],u["salad_r"]),
             *[p.nums(u[j]["beta"],u[j]["p"],u[j]["holm"]) for j in ("cook","salad","contrast")])
    b=first(v,t)
    for k,u in b.items():
        print("STOOL",k,*[p.nums(w["beta"],*w["ci"],w["p"],w["holm"]) for w in u.values()])
    p.write(__file__,dict(history=h,validation=a,markers=b),["pe_preparation","pe_expanded","pe_calibration"])


if __name__=="__main__":
    main()
