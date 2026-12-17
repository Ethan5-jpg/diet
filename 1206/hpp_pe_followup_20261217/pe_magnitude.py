"""Is a new change report associated with larger changes in either direction?

Match three recorded days per visit. Compare absolute change, squared change
corrected for within-visit variance under an independent-day model, and
cross-products using disjoint halves. No assumption about the sign of change
is required. Adjacent days can be correlated, so these are sensitivity checks.
"""
import pe_core as p
import pe_records as rec
import pe_expanded as ex
import pe_stats as st
import pe_sources as src
from inventory import DAY,PID,FAM,check
import numpy as np
import pandas as pd

SEED=575001
RANDOM=499
KEYS=("density","veg","plant4")


def daily(h):
    people=h.copy()
    people["gut_date"]=pd.NaT
    q=rec.da.daily(people)
    a=[]
    for i in range(0,len(people),480):
        u=people.iloc[i:i+480]
        days=q.loc[q[PID].isin(u.index)]
        v=rec.events(u,days)
        tag=src.categorize(v.category,src.GROUPS)
        z=days.set_index(DAY)
        for col,keys in (("veg",["veg"]),("plant4",["veg","fruit","pulse","nuts"])):
            val=v.loc[tag.isin(keys)].groupby(DAY).fiber.sum().reindex(z.index,fill_value=0.)
            z[col]=1000.*val/z.energy_kcal
        a.append(z.reset_index())
    table=pd.concat(a).sort_values([PID,"date"])
    check((table.veg<=table.plant4+1.e-7).all() and (table.plant4<=table.density+1.e-7).all(),"categories")
    return table


def diff(u,v,rng):
    def sample(w):
        i=np.argsort(rng.random((RANDOM,len(w))),axis=1)[:,:3]
        return w[i].mean(axis=1)
    def noise(w):
        return w.var(0,ddof=1)/len(w)
    check(min(len(u),len(v))>=3,"days")
    x=v.mean(0)-u.mean(0)
    h=[v[j::2].mean(0)-u[j::2].mean(0) for j in (0,1)]
    return dict(delta=x,magnitude=abs(x),three=np.abs(sample(v)-sample(u)).mean(0),
                cross=h[0]*h[1],corrected=x*x-noise(u)-noise(v),
                daily=(u.std(0,ddof=1)+v.std(0,ddof=1))/2.)


def measurements(q,t):
    a={}
    rng=np.random.default_rng(SEED)
    for key,rows in q.groupby([PID,"research_stage"],observed=True):
        a[key]=rows[list(KEYS)].to_numpy(float)
    values=[diff(a[i,p.co.FIRST],a[i,p.co.AWAY],rng) for i in t.index]
    return {k:np.stack([v[k] for v in values]) for k in values[0]}


def main():
    p.prepare()
    ref=p.result("pe_stability")
    h,q0,q1,p0,p1=ex.pool()
    flags=ex.subsets(q0,q1,p0,p1)
    ok=flags["past"]
    t=h.loc[ok]
    aa=measurements(daily(t),t)
    check(np.allclose(aa["delta"][:,0],(p1.fiber-p0.fiber).loc[ok]),"matched windows")
    d0=q0.loc[ok,p.co.STABLE].ne(0).to_numpy(float)
    d1=q1.loc[ok,p.co.STABLE].ne(0).to_numpy(float)
    g=p.groups(t[FAM])
    gaps=(p1["first"]-p0["first"]).dt.days.loc[ok]
    c=np.c_[np.ones(len(t)),t.age_calendar_years,t.sex_code,gaps/365.25,p0.loc[ok,"days"],p1.loc[ok,"days"]]
    out={}
    tests=[]
    for label,d in (("new",d1),("repeated",d1),("past",d0)):
        use=flags[label].loc[ok].to_numpy()
        x=d[use]
        grp=p.groups(g[use])
        ctl=c[use]
        if label=="repeated":
            ctl=np.c_[ctl,d0[use]]
        for j,key in enumerate(KEYS):
            for name,val in aa.items():
                y=val[use,j]
                a,b=[float(y[x==i].mean()) for i in (0,1)]
                q=st.test(ctl,x,y,grp)[0]
                q.update(no=a,yes=b)
                out[".".join([label,key,name])]=q
                tests.append(q)
                if label=="new" and name=="magnitude":
                    check(np.isclose(b-a,ref["report"]["estimate"][2][3][j]),"day aggregate")
    p.st.correct(tests,"holm")
    for k,r in out.items():
        print(k,p.nums(r["no"],r["yes"],r["beta"],*r["ci"],r["p"],r["holm"]))
    p.write(__file__,dict(rows=out,seed=SEED,random=RANDOM),["pe_stability"])


if __name__=="__main__":
    main()
