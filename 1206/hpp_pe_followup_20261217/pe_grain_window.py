"""Measured food sources in the PE1 < diary < stool2 window.

This tests the first regression in a third set of households. Also estimate
the PE interaction with either stool on exactly these participants. The
later diet and stool follow PE1 and cannot mediate its earlier value.
"""
import pe_core as p
import pe_stats as st
import pe_flank as flank
import pe_flank_food as foods
import pe_vegetable as veg
import pe_lipids as lip
import pe_grains as gr
import pe_grain_checks as gc
import numpy as np
from inventory import check,PID


def inputs(r):
    days=veg.daily(r.t,p.co.AWAY)
    h,ok=foods.rows(r.t,days)
    after=flank.late(r)
    ok&=np.isfinite(after).all(1)
    v=r.t.loc[ok]
    summary=h.loc[ok]
    sub=days.loc[days[PID].isin(v.index)&days.date.gt(days[PID].map(v.y1))&
                 days.date.lt(days[PID].map(v.gut2_date))]
    check(len(v)==74 and np.allclose(sub.groupby(PID).size().reindex(v.index),summary.days),
          "matched late records")
    x=gr.partition(v,sub,summary.density.to_numpy(float))[0]
    check(np.allclose(x[:,0],summary.fiber),"same vegetable measure")
    shift=np.c_[(v.gut2_date-v.y1).dt.days/30,(v.gut2_date-summary.end).dt.days/30,
                summary.days,np.log(summary.kcal)]
    designs=dict(basic=r.controls["basic"][ok],full=r.c[ok],timed=np.c_[r.c[ok],shift])
    a,b=(flank.axes(z[ok]) for z in (r.raw[r.sel],after))
    y=lip.panels(r)
    return designs,r.d[ok],p.groups(r.g[ok]),x,a,b,dict(PE=y["PE"][ok],mol=y["pe_36:3"][ok])


def check_diet(designs,d,g,x,a,b):
    rows={}
    for label,c in designs.items():
        for method,z in (("three",gr.three(x)),("five",gr.broad(x))):
            # Equal exchange with vegetable at fixed total fiber and
            # measured covariates.
            u=np.c_[c,d,z[:,0]+z[:,1],z[:,2:]]
            for j,k in enumerate((*p.LABELS,"triad")):
                key=".".join((label,method,k))
                w=z[:,1]
                old=a[:,j]
                now=b[:,j]
                earlier=st.test(u,w,old,g)[0]
                later=st.test(np.c_[u,old,d*old],w,now,g)[0]
                direct=st.test(u,w,now-old,g)[0]
                rows[key]=dict(prior=earlier,follow=later,difference=direct)
    p.st.correct([v for a in rows.values() for v in a.values()],"holm")
    return rows


def check_pe(designs,d,g,x,a,b,targets):
    z=gr.three(x)
    rows={}
    for label in ("full","timed"):
        for key,pair in targets.items():
            v=p.scaled(pair)
            for j,name in enumerate((*p.LABELS,"triad")):
                for phase in ("change","conditioned"):
                    c=p.precov(designs[label],d,v,phase)
                    y=p.series(v)[phase]
                    results=[]
                    for m in (a[:,j],b[:,j]):
                        h=gc.controls(c,z,m,d)
                        r,inf,_=st.single(h,z[:,1],d,m,y,g)
                        results.append((r["gap"],inf))
                    (k,u),(l,w)=results
                    tag=".".join((label,key,name,phase))
                    rows[tag]=dict(prior=k,follow=l,difference=st.compare(k,u,l,w))
    p.st.correct([v for a in rows.values() for v in a.values()],"holm")
    return rows


def main():
    p.prepare()
    p.result("pe_grains")
    p.result("pe_grain_checks")
    p.result("pe_flank_food")
    data=inputs(p.cohort())
    c,d,g,x,a,b,t=data
    meta=dict(n=len(d),nf=int(g.max()+1),yes=int(d.sum()))
    print("N",meta)
    results=dict(stool=check_diet(*data[:-1]),pe=check_pe(*data))
    for label,rows in results.items():
        print("TESTS",label,len(rows)*3,sum(z["holm"]<.05 for r in rows.values() for z in r.values()))
        for key,r in rows.items():
            if (any(a["p"]<.05 for a in r.values()) or "triad" in key or
                ("rectale" in key and label=="stool")):
                print("ORDERED",label,key,p.nums(*[r[t][k] for t in ("prior","follow","difference")
                    for k in ("beta","p","holm")],*r["follow"]["ci"]))
    p.write(__file__,dict(meta=meta,**results),["pe_grains","pe_grain_checks","pe_flank_food"])


if __name__=="__main__":
    main()
