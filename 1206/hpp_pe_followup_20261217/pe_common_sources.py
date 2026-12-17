"""Same pre-stool food and microbial regression across three household sets.

For each of ten pairwise food substitutions and four microbial measures,
report estimates per set, inverse-variance summary, heterogeneity and tests
of same-direction support in at least two or all three sets. This is a
post-selection analysis within the same study, not prospective replication.
No serum measurement is tested as the outcome.
"""
from itertools import combinations
import pe_core as p
import pe_grains as g
import pe_reference as ref
import pe_calibration as cal
import pe_records as rec
import pe_vegetable as veg
import pe_flank as flank
import pe_flank_food as win
import numpy as np
import pandas as pd
from scipy.stats import norm,chi2
from inventory import PID,FAM,check

FOODS=("veg","grain","fruit","nuts_pulses","other")
AXES=(*p.LABELS,"triad")


def panels(r):
    t,q,*_=g.ln.paired()
    ab=g.ln.sh.track.second(t,r.parts[6])
    u=rec.da.daily(t)
    days=u.loc[u.research_stage.eq(p.co.AWAY)]
    def mask(a):
        return a[:,p.panel_indices(r.parts[6])]
    yield "repeat",t,days,t.r_gut_date,r.parts[5].loc[t.index],mask(ab)
    v=ref.panel(r)
    v=v.loc[cal.independent(r,v)]
    a=rec.da.daily(v)
    m,idx=p.pa.sf.stool(v,r.parts[6])
    check(idx.equals(v.index),"reference alignment")
    yield "reference",v,a.loc[ref.eligible(v,a)],v.gut_date,v[FAM],mask(m)
    z=veg.daily(r.t,p.co.AWAY)
    _,ok=win.rows(r.t,z)
    late=flank.late(r)
    ok&=np.isfinite(late).all(1)
    w=r.t.loc[ok]
    a=z.loc[z[PID].isin(w.index)&z.date.gt(z[PID].map(w.y1))&
            z.date.lt(z[PID].map(w.gut2_date))]
    yield "serum",w,a,w.gut2_date,w[FAM],late[ok]


def build(t,days,stool,family,raw):
    v=days.groupby(PID).agg(n=("date","size"),last=("date","max"),kcal=("energy_kcal","mean"),
                             density=("density","mean")).reindex(t.index)
    check((v.n>=3).all() and v["last"].lt(stool).all() and family.notna().all(),"order")
    x=g.broad(g.partition(t,days,v.density.to_numpy(float))[0])
    m=np.log1p(np.c_[raw,raw.sum(1)]/.0001)
    yr=(stool-pd.Timestamp("2019-01-01")).dt.days/365.25
    age=(t.age_calendar_years-50.)/10.
    sex=t.sex_code
    gap=(stool-v["last"]).dt.days
    c=np.c_[np.ones(len(t)),age,age*age,sex,age*sex,yr,np.cos(2*np.pi*yr),np.sin(2*np.pi*yr),
            np.log(v.kcal),v.n,np.log1p(gap)].astype(float)
    info=dict(n=len(t),nf=int(family.nunique()),days=float(v.n.median()),gap=float(gap.median()))
    check(np.isfinite(c).all() and np.isfinite(m).all(),"common variables")
    return c,p.groups(family),x,m,info


def contrasts(c,fam,x,m):
    eye=np.eye(len(FOODS))
    out={}
    for j,name in enumerate(AXES):
        b,u,*_=p.st.fit(c,x,m[:,j],fam)
        for i,k in combinations(range(len(FOODS)),2):
            w=eye[k]-eye[i]
            key=".".join((FOODS[k],FOODS[i],name))
            out[key]=p.st.interval(w@b,u@w)
    return out


def support(beta,prob,r):
    # Bonferroni partial conjunction for each direction, followed by
    # Bonferroni over the two directions. Requires no between-set independence.
    n=len(beta)
    one=np.where(beta>=0,prob/2,1.-prob/2)
    other=np.where(beta<0,prob/2,1.-prob/2)
    bound=(n-r+1)*min(np.sort(one)[r-1],np.sort(other)[r-1])
    return min(1.,float(2*bound))


def combine(rows):
    out={}
    for k in rows[0]:
        b,se,pr=np.array([[v[k][q] for q in ("beta","se","p")] for v in rows]).T
        w=1./se**2
        est=w@b/w.sum()
        sd=1/np.sqrt(w.sum())
        stat=w@((b-est)**2)
        pool=dict(beta=float(est),ci=[float(est-1.96*sd),float(est+1.96*sd)],
                  p=float(2*norm.sf(abs(est)/sd)))
        out[k]=dict(pool=pool,second=dict(p=support(b,pr,2)),third=dict(p=support(b,pr,3)),
                    heterogeneity=dict(p=float(chi2.sf(stat,len(rows)-1))))
    for q in ("pool","second","third","heterogeneity"):
        p.st.correct([z[q] for z in out.values()],"holm")
    return out


def main():
    p.prepare()
    p.result("pe_grains")
    p.result("pe_grain_window")
    data={}
    meta={}
    seen=set()
    for tag,t,days,when,family,m in panels(p.cohort()):
        check(not (seen&set(family)),"no family reuse")
        seen.update(family)
        *a,info=build(t,days,when,family,m)
        data[tag]=a
        meta[tag]=info
        print("PANEL",tag,info,flush=True)
    check([v["n"] for v in meta.values()]==[690,989,74],"matched samples")
    results={}
    for label,fn in (("scaled",p.io.dosage),("log",lambda x:x)):
        values={k:contrasts(c,fam,x,fn(m)) for k,(c,fam,x,m) in data.items()}
        result=combine(list(values.values()))
        check(len(result)==40,"all contrasts")
        results[label]=dict(values=values,summary=result)
        print("FAMILY",label,*[sum(v[q]["holm"]<.05 for v in result.values())
                        for q in ("pool","second","third","heterogeneity")])
        for k,v in sorted(result.items(),key=lambda z:z[1]["pool"]["p"]):
            if k.startswith("grain.veg.") or v["second"]["holm"]<.05 or v["pool"]["holm"]<.05:
                w=v["pool"]
                print("REPEAT",label,k,p.nums(*[a[k][q] for a in values.values() for q in ("beta","p")],
                    w["beta"],*w["ci"],*[v[q]["holm"] for q in ("pool","second","third")],
                    v["heterogeneity"]["p"]))
    p.write(__file__,dict(meta=meta,results=results),["pe_grains","pe_grain_window"])


if __name__=="__main__":
    main()
