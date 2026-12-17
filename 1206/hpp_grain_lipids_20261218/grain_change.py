"""Within-person dietary change and subsequent stool.

Use repeated food and stool in 690 people outside the serum panel. Compare
the recent diary controlling the old one and both initial taxa, an analysis
of changes, a delayed analysis and the opposite lead-lag direction.
"""
import gbase as g
import gfood as f
import gsplit as s
from gbase import p,check
import numpy as np

NAMES=tuple(g.OFFICIAL)


def models(c,gid,x0,x1,m0,m1,names):
    out={}
    m=p.io.dosage(m0)
    diff=p.io.dosage(m1-m0)
    current=p.io.dosage(m1)
    for tag,z,x,y in [("recent",np.c_[c,x0,m],x1,current),
                      ("delta",c,x1-x0,diff),
                      ("delay",np.c_[c,m],x0,current),
                      ("reverse",np.c_[c,x0],x1,m)]:
        out[tag]={k:s.estimates(z,gid,x,y[:,j],names) for j,k in enumerate(g.SPECIES)}
    for field in ("swap","difference"):
        a=[r for row in out.values() for v in row.values() for r in v[field].values()]
        p.st.correct(a,"holm")
        for r,q in zip(a,p.adjusted([v["p"] for v in a],method="bh")):
            r["q"]=float(q)
    p.st.correct([v["equal"] for row in out.values() for v in row.values()],"holm")
    return out


def main():
    g.prepare()
    g.result("grain_map")
    t,gid,c,days,(m0,m1),_,_=s.two_visits()
    ev=[f.read_events(t,d) for d in days]
    x0,x1=[s.matrix(t,d,a,NAMES)[0] for d,a in zip(days,ev)]
    check(np.allclose(t.fiber,x0.sum(1)) and np.allclose(t.r_fiber,x1.sum(1)),"visits")
    ans=models(c,gid,x0,x1,m0,m1,NAMES)
    meta={}
    for i,name in enumerate(NAMES):
        a,b=x0[:,i+1],x1[:,i+1]
        meta[name]=dict(first=float(a.mean()),recent=float(b.mean()),sd=float((b-a).std(ddof=1)),
                        ever=g.count((a+b)>0),both=g.count((a*b)>0))
        print("DIARY",name,meta[name])
    for k,row in ans.items():
        for j,z in row.items():
            print("JOINT",k,j,g.show(z["broad"]["beta"],z["broad"]["p"],z["equal"]["p"]))
            if k=="delta":
                code="rectale" if j=="E" else "adolescentis"
                old=p.result("pe_grains")["primary"]["delta."+code]
                check(np.isclose(z["broad"]["beta"],old["beta"]),"matched delta")
            for field in ("swap","difference"):
                for name,v in z[field].items():
                    if (k in ("recent","delta") and field=="swap") or v["p"]<.02:
                        print(field,k,j,name,g.show(v["beta"],*v["ci"],v["p"],v["q"],v["holm"],v.get("part",0)))
    g.write(__file__,dict(n=len(t),nf=int(gid.max()+1),meta=meta,models=ans),["grain_map"])


if __name__=="__main__":
    main()
