"""Use both diary-stool visits to separate remote and recent associations.

Diary A precedes stool A, which precedes diary B and then stool B. No pair
contains a repeated-serum household. Also check whether an earlier species
modifies an observed food association with another species at the later visit.
These observational timing checks have no PE outcome.
"""
import pe_core as p
import pe_stats as st
import pe_longitudinal as ln
import pe_item_tracking as it
import numpy as np
from itertools import permutations
from inventory import check

DIETS=("fiber","all_fiber","hot_weight","unknown_fiber")
AXES=("triad",*p.LABELS)


def data():
    t,q,g,c,dy=ln.paired()
    valid,earlier,d=ln.history(t,q)
    check(t["last"].lt(t.gut_date).all() and t.gut_date.lt(t.r_first).all() and
          t.r_last.lt(t.r_gut_date).all(),"diary, stool, diary, stool")
    pre,post=it.diary(t)
    pre["fiber"]=t.fiber
    post["fiber"]=t.r_fiber
    x=np.stack([v[list(DIETS)].to_numpy(float) for v in (pre,post)],axis=2)
    a=p.io.s.joined()
    ab,names=p.io.s.abundance(a)
    def measure(b):
        raw=b[:,p.panel_indices(names)]
        return np.log1p(np.c_[raw.sum(1),raw]/.0001)
    m=np.stack([measure(ab[a.index.get_indexer(t.index)]),measure(ln.sh.track.second(t,names))],axis=2)
    check(np.allclose(p.io.dosage(m[:,:,1]-m[:,:,0]),dy[:,2:]),"same measured species")
    # Host variables, first dietary energy and recording days, dates and time
    # intervals only for comparisons involving the earlier visit.
    base=np.c_[ln.confounders(t,np.ones(len(t),bool)),t[["r_gap","season1","season2"]],
               t.role.eq("reserved"),t.role.eq("outside"),(t.gut_date-t["last"]).dt.days/30]
    meta=dict(n=len(t),nf=int(g.max()+1),history=int(valid.sum()),early=int(earlier.sum()),
        days=[float(z.dt.days.median()) for z in (t.gut_date-t["last"],t.r_first-t.gut_date,
            t.r_gut_date-t.r_last)])
    print("SAMPLE",meta,flush=True)
    return meta,(base,c,x,m,g,valid,d)


def slopes(base,control,food,marker,g):
    a,b=p.io.dosage(food).T
    u,v=p.io.dosage(marker).T
    w,iw=st.test(np.c_[base,u],a,v,g)
    h,ih=st.test(np.c_[base,a],u,b,g)
    # The difference compares standardized coefficients and is not a test
    # of causality. Baseline and follow-up measurements have different errors.
    out=dict(remote=w,reverse=h,contrast=st.compare(w,iw,h,ih))
    out["recent"]=st.test(np.c_[control,u,a],b,v,g)[0]
    out["adjusted_remote"]=st.test(np.c_[control,u,b],a,v,g)[0]
    out["recent_simple"]=st.test(np.c_[base,u,a],b,v,g)[0]
    return out


def first_interaction(c,food,base_mod,m,g,d=None):
    x0,x=p.io.dosage(food).T
    y0,y=p.io.dosage(m).T
    z=p.io.dosage(base_mod)
    other=np.c_[y0,x0,z*y0,z*x0]
    if d is None:
        return p.st.product(np.c_[c,other],x,z,y,g)
    a=st.single(np.c_[c,other,other*d[:,None]],x,d,z,y,g)[0]
    return dict(**a["gap"],no=a["stable"]["beta"],yes=a["changed"]["beta"])


def analyze(base,c,x,m,g,valid,d):
    track={}
    interactions={}
    by_history={}
    for j,name in enumerate(DIETS):
        keep=np.isfinite(x[:,j]).all(1)
        for k,axis in enumerate(AXES):
            rows=slopes(base[keep],c[keep],x[keep,j],m[keep,k],p.groups(g[keep]))
            for label,a in rows.items():
                a.update(n=int(keep.sum()))
                track[".".join((name,axis,label))]=a
        for mod,resp in permutations((1,2,3),2):
            key=".".join((name,AXES[mod],AXES[resp]))
            for sel,dest,history in ((keep,interactions,False),(keep&valid,by_history,True)):
                a=first_interaction(c[sel],x[sel,j],m[sel,mod,0],m[sel,resp],p.groups(g[sel]),
                    d[sel] if history else None)
                a.update(n=int(sel.sum()))
                dest[key]=a
    p.st.correct(list(track.values()),"holm")
    p.st.correct(list(interactions.values())+list(by_history.values()),"holm")
    return dict(track=track,interaction=interactions,history=by_history)


def main():
    p.prepare()
    p.result("pe_item_tracking")
    p.result("pe_tracking")
    meta,inputs=data()
    result=analyze(*inputs)
    for kind,rows in result.items():
        print("TESTS",kind,len(rows),sum(a["holm"]<.05 for a in rows.values()))
        for k,a in rows.items():
            if a["p"]<.05 or (kind=="track" and k.split(".")[1] in ("adolescentis","rectale")) or (
                    kind!="track" and ".rectale.adolescentis" in k):
                print("LAG",kind,k,a["n"],p.nums(a["beta"],*a["ci"],a["p"],a["holm"],
                    *([a["no"],a["yes"]] if "no" in a else [])))
    p.write(__file__,dict(meta=meta,**result),["pe_item_tracking","pe_tracking"])


if __name__=="__main__":
    main()
