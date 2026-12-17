"""Match vegetable measures and flanking stools on the same PE participants.

Only include diary dates after the follow-up blood and before the next stool.
For stool change, use those later stools as outcomes. For PE comparisons,
the later stools are strictly post-outcome timing controls.
"""
import pe_core as p
import pe_stats as st
import pe_cooked as ck
import pe_flank as flank
import pe_vegetable as veg
import numpy as np
from inventory import PID,check


def rows(t,q):
    lo=q[PID].map(t.y1)
    hi=q[PID].map(t.gut2_date)
    keep=q.date.gt(lo)&q.date.lt(hi)
    h=veg.means(t,q.loc[keep])
    ok=h.days.ge(3)
    check(h.loc[ok].start.gt(t.loc[ok].y1).all() and h.loc[ok].end.lt(t.loc[ok].gut2_date).all(),
          "ordered days")
    return h,ok.to_numpy()


def later(c,d,g,x,base,late):
    b,u,*_=p.st.fit(np.c_[c,d,base,d*base],np.c_[x,d*x],late,g)
    a=st.test(np.c_[c,d,base,d*base],x,late,g)[0]
    return dict(shared=a,interaction=p.st.interval(b[1],u[:,1]),
                no=p.st.interval(b[0],u[:,0]),yes=p.st.interval(b.sum(),u.sum(1)))


def analyze(r):
    logs=veg.daily(r.t,p.co.AWAY)
    h,ok=rows(r.t,logs)
    b=flank.late(r)
    first=r.raw[r.sel]
    q=np.log1p(ck.codes(r.t)[ck.COOK])
    w=h.fiber.to_numpy(float)
    ok&=np.isfinite(b).all(1)
    y=p.scaled(r.y[ok])
    c=r.c[ok]
    d=r.d[ok]
    g=p.groups(r.g[ok])
    t=r.t.loc[ok]
    hh=h.loc[ok]
    shift=np.c_[(t.gut2_date-t.y1).dt.days/30.,(t.gut2_date-hh.end).dt.days/30.,hh.days,np.log(hh.kcal)]
    meta=dict(n=len(d),nf=int(g.max()+1),changed=int(d.sum()),
              start=float((hh.start-t.y1).dt.days.median()),end=float((t.gut2_date-hh.end).dt.days.median()))
    x=p.io.dosage(w[ok])
    raw=np.stack([first[ok],b[ok]])
    v=[flank.axes(a) for a in raw]
    checks={}
    tests=[]
    for j,m in enumerate((*p.LABELS,"triad")):
        z=v[0][:,j]
        f=v[1][:,j]
        for k,u in (("basic",r.controls["basic"][ok]),("full",c),("timed",np.c_[c,shift])):
            a=later(u,d,g,x,z,f)
            tests.extend([a["shared"],a["interaction"]])
            checks[k+"."+m]=a
    p.st.correct(tests,"holm")
    match=ok&np.isfinite(q)
    t=r.t.loc[match]
    axes=[flank.axes(a[match]) for a in [first,b]]
    food=p.io.dosage(np.c_[q[match],w[match]]).T
    results=flank.same(r.c[match],r.d[match],p.scaled(r.y[match]),p.groups(r.g[match]),food,axes)
    meta.update(matched=int(match.sum()),matched_yes=int(r.d[match].sum()),
                matched_nf=int(len(np.unique(r.g[match]))))
    return meta,checks,results


def main():
    p.prepare()
    p.result("pe_flank")
    p.result("pe_vegetable")
    meta,checks,results=analyze(p.cohort())
    print("CALENDAR",meta)
    for tag,item in checks.items():
        a,b=item["shared"],item["interaction"]
        print(tag,p.nums(a["beta"],*a["ci"],a["p"],a["holm"],b["beta"],b["p"],b["holm"]))
    for k,v in results.items():
        print(k,*[p.nums(*[v[tag]["gap"][j] for j in ("beta","p","maxp")])
                      for tag in ("00","01","10","11")])
        print(k+"-diff",*[p.nums(v[tag]["beta"],v[tag]["p"],v[tag]["holm"])
                      for tag in ("00-01","00-10","10-11","01-11")])
    p.write(__file__,dict(calendar=meta,checks=checks,matched=results),["pe_flank","pe_vegetable"])


if __name__=="__main__":
    main()
