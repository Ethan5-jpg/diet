"""Validate the interpretation of intake and type questions with actual food diaries.

Use Q -> diary -> M in separate families. Only assess transfer of measurement
to the much later diaries of the serum panel. No serum is predicted here.
"""
import gbase as g
import gproxy as z
import gserum as a
import numpy as np
from gbase import p,check


def main():
    g.prepare()
    g.result("grain_seventeen")
    t,q,h,c,obs=z.donor()
    print("EARLY",len(t),h.max()+1,flush=True)
    early=z.agreement(q,h,c,obs)
    for k,r in early.items():
        if r["holm"]<.05 or k.startswith("flakes."):
            print("MATCH",k,r["n"],r["support"],g.show(r["beta"],r["rho"],r["p"],r["holm"],r.get("yes",0),r.get("no",0)))
    v=a.inputs()
    ab,idx=p.pa.sf.stool(t,v["taxa"])
    check(idx.equals(t.index) and not set(t[g.FAM])&set(v["family"]),"first stage isolation")
    m=g.logeb(ab,v["taxa"])
    first={}
    for label,x in a.reports(q).items():
        ok=x.notna().to_numpy()
        w=a.exposure(x.loc[ok].to_numpy(float),label in a.CHOICES)
        for j,k in enumerate(g.SPECIES):
            first[label+"."+k]=dict(n=len(w),**z.calc(c[ok],w,p.io.dosage(m[ok,j]),p.groups(h[ok])))
    a.correct(list(first.values()))
    for k,r in first.items():
        print("FIRST",k,r["n"],g.show(r["beta"],r["p"],r["holm"]))
    dest,late,timing=z.cohort_late(v)
    print("LATE",timing)
    pos=v["t"].index.get_indexer(dest.index)
    check((pos>=0).all(),"late alignment")
    follow=z.agreement(dest,p.groups(dest[g.FAM]),v["basic"][pos],late)
    for k,r in follow.items():
        if r["p"]<.05 or k in ("whole.wholebread","bread.allbread","oatmeal.oats","flakes.cereal_other"):
            print("LATE",k,r["n"],r["support"],g.show(r["beta"],r["rho"],r["p"],r["holm"]))
    sources=list(z.SOURCES)
    y=obs[sources].to_numpy(float)
    cv,ref=z.cross(q,h,y)
    pred=z.predict(z.features(q),y,z.features(dest))
    truth=late[sources].to_numpy(float)
    info={}
    for j,k in enumerate(sources):
        score=float(1-np.mean((cv[:,j]-y[:,j])**2)/np.mean((ref[:,j]-y[:,j])**2))
        cor=float(np.corrcoef(cv[:,j],y[:,j])[0,1])
        u=truth[:,j]
        r=float(np.corrcoef(pred[:,j],u)[0,1]) if np.count_nonzero(u)>=10 and u.std()>0 else None
        info[k]=dict(cross_r=cor,gain=score,late_r=r)
        print("PREDICT",k,round(cor,5),round(score,5),round(r,5) if r is not None else "NA")
    g.write(__file__,dict(n=len(t),nf=int(h.max()+1),early=early,first=first,timing=timing,late=follow,info=info),["grain_seventeen"])


if __name__=="__main__":
    main()
