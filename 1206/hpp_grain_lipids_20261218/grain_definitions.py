"""Re-evaluate food sources under alternative descriptor definitions.

The full label is primary. The short field, explicit whole descriptors,
priority to bread shape, and moving mixed dishes to residual categories
are alternative definitions, not additional independent samples.
"""
import gbase as g
import glabels as l
import gsplit as s
import gcohort as h
import gresample as r
import gserum as a
from gbase import p,check
import numpy as np

METHODS=("main","short","simple","explicit","form")
TARGETS={"flat":"E","roll":"B","other_bread":"E","whole_loaf":"E","light":"E",
         "pasta":"B","rice":"E","bulgur":"B","cereal_other":"E","oats":"B","granola":"B"}


def build(t,days):
    ev=h.load(t,days)
    panels={}
    for name in METHODS:
        x=l.build(t,days,ev,"short" if name=="short" else "full",
                  "main" if name=="short" else name)[0]
        if name!="main":
            check(np.allclose(s.pooled(x),s.pooled(panels["main"])),"fixed broader diet")
        panels[name]=x
    return panels


def compare(c,h,x,ref,m):
    z,w=s.replace(x)
    out={}
    for key,marker in TARGETS.items():
        j=l.NAMES.index(key)
        n=int((np.abs(w[:,j])>1.e-8).sum())
        v0=ref[:,j+1]
        if n<30 or v0.std()<1.e-8:
            continue
        ctl=np.c_[c,z,np.delete(w,j,axis=1)]
        v=w[:,[j]]
        projection=p.orthogonal(ctl)
        if np.linalg.norm(v-projection@(projection.T@v))<1.e-6:
            continue
        b,u,_=r.delete(ctl,v,m[:,g.SPECIES.index(marker)],h)
        out[key]=dict(n=n,r=float(np.corrcoef(w[:,j],v0)[0,1]),
                      taxon=marker,**p.st.interval(b[0],u[:,0]))
    return out


def main():
    g.prepare()
    old=g.result("grain_seventeen")["rows"]
    rows={}
    for panel,t,gid,c,days,logs,raw,names in h.family_panels():
        now=build(t,days[-1])
        y=p.io.dosage(logs[-1])
        if panel=="pair":
            before=build(t,days[0])
            m=p.io.dosage(logs[0])
            delta=p.io.dosage(logs[1]-logs[0])
        for key,x in now.items():
            if panel=="pair":
                x0=before[key]
                models=[("recent",np.c_[c,x0,m],x,now["main"],y),
                        ("delta",c,x-x0,now["main"]-before["main"],delta),
                        ("delay",np.c_[c,m],x0,before["main"],y)]
            else:
                models=[(panel,c,x,now["main"],y)]
            for label,z,v,ref,target in models:
                ans=compare(z,gid,v,ref,target)
                if key=="main":
                    for food,w in ans.items():
                        check(np.isclose(w["beta"],old[label][TARGETS[food]]["swap"][food]["beta"]),
                              "original slopes")
                rows.setdefault(label,{})[key]=ans
        print("DEF",panel,flush=True)
    alltests=[v for w in rows.values() for k,r0 in w.items() for v in r0.values()]
    print("FAMILY",a.correct(alltests,len(TARGETS)*len(rows)*len(METHODS)))
    for tag,block in rows.items():
        for k,taxon in TARGETS.items():
            items=[w[k] for w in block.values() if k in w]
            if not items:
                continue
            if tag=="independent" or min(w["p"] for w in items)<.02:
                print("LABEL",tag,k,taxon,len(items),g.show(min(w["r"] for w in items)),
                      *[g.show(*[w[s0] for s0 in ("beta","p","holm")]) for w in items])
    g.write(__file__,dict(rows=rows,methods=METHODS),["grain_seventeen"])


if __name__=="__main__":
    main()
