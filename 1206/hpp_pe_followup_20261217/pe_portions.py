"""Translate molecular interactions to fixed diet levels and microbial quartiles.

Check joint two-dimensional support in each history group, not just ranges
on the individual axes. Evaluate the identical physical anchors with and
without curvature and refit after removing each household. Contrasts are
associations. Late diaries are compared only retrospectively.
"""
from itertools import product
import pe_core as p
import pe_stats as st
import pe_wild as w
import numpy as np
from scipy.spatial import ConvexHull
from scipy.stats import t
from inventory import check

LABELS=("no_low","no_high","yes_low","yes_high","no_delta","yes_delta","gap")


def standardize(raw,limits):
    low,high=np.quantile(raw,[.01,.99])
    a=np.clip(raw,low,high)
    check(a.std()>0,"variation")
    return tuple((np.clip(v,low,high)-a.mean())/a.std(ddof=1) for v in (raw,limits))


def support(x,z,d,u,v):
    points=np.array(list(product(u,v)))
    values=[]
    for j in (0,1):
        a=np.c_[x[d==j],z[d==j]]
        eq=ConvexHull(a).equations
        inside=np.max(points@eq[:,:2].T+eq[:,2],axis=1)<=1.e-9
        radius=np.sort(np.linalg.norm(points[:,None,:]-a,axis=2),axis=1)[:,9]
        values.append(dict(inside=inside.tolist(),tenth=radius.tolist()))
    return values


def design(x,z,d,curve):
    a=np.c_[np.ones(len(x)),z,x,x*z]
    if curve:
        a=np.c_[a,x*x,z*z,x*x*z,x*z*z]
    return np.c_[a[:,1:],a*d[:,None]]


def vectors(u,v,curve):
    # Order within each history level: low and high marker levels.
    a=np.array(list(product((0.,1.),v,u)))
    b=design(a[:,2],a[:,1],a[:,0],curve)
    r=b[1::2]-b[::2]
    q=r[1::2]-r[::2]
    return np.vstack([r,q,q[1]-q[0]])


def estimates(c,x,z,d,y,g,u,v,curve):
    a=design(x,z,d,curve)
    w=vectors(u,v,curve)
    b,inf,*_=p.st.fit(c,a,y,g)
    point=w@b
    rows={k:p.st.interval(value,inf@weight) for k,value,weight in zip(LABELS,point,w,strict=True)}
    check(np.isclose(point[-1],point[3]-point[2]-point[1]+point[0]),"anchor contrast")
    if not curve:
        q=st.single(c,x,d,z,y,g)[0]["gap"]
        check(np.isclose(point[-1],(u[1]-u[0])*(v[1]-v[0])*q["beta"]),"dose identity")
    nh=g.max()+1
    drop=[]
    for j in range(nh):
        use=g!=j
        r=st.residual(c[use],np.c_[a[use],y[use]])
        beta,_,rank,_=np.linalg.lstsq(r[:,:-1],r[:,-1],rcond=1.e-10)
        check(rank==a.shape[1],"deletion rank")
        drop.append(w@beta)
    drop=np.stack(drop)
    for j,k in enumerate(LABELS):
        se=drop[:,j].std()*np.sqrt(nh-1.)
        half=t.ppf(.975,nh-1)*se
        rows[k].update(jack=[float(point[j]-half),float(point[j]+half)],
                       range=[float(drop[:,j].min()),float(drop[:,j].max())])
    return rows


def main():
    p.prepare()
    p.result("pe_pair_roles")
    p.result("pe_sizes")
    r=p.cohort()
    a=r.raw[r.sel]
    markers=dict(T=a.sum(1),RE=a[:,0]+a[:,2],E=a[:,2])
    diary=w.prep.attach(r)[0]["full"].hot_weight.to_numpy(float)
    foods=dict(form=(np.log1p(w.ck.codes(r.t)[w.ck.COOK]),np.log1p([2.,4.])),
               item=(diary,np.array([0.,50.])))
    pair=w.lip.panels(r)["pe_36:3"]
    records={}
    meta={}
    for food,(raw,units) in foods.items():
        keep=np.isfinite(raw)&np.isfinite(pair).all(1)
        d,g=r.d[keep],p.groups(r.g[keep])
        x,u=standardize(raw[keep],units)
        y=p.scaled(pair[keep])
        for key,m in markers.items():
            a=m[keep]
            quartiles=np.quantile(a,[.25,.75],method="nearest")
            z,v=standardize(np.log1p(a/.0001),np.log1p(quartiles/.0001))
            prefix=food+"."+key
            h=support(x,z,d,u,v)
            meta[prefix]=dict(n=len(g),percent=(100*quartiles).tolist(),support=h)
            print("COVER",prefix,len(g),p.nums(*(100*quartiles)),[sum(t["inside"]) for t in h],
                  p.nums(*[max(t["tenth"]) for t in h]),flush=True)
            for phase in ("change","conditioned"):
                c=p.precov(r.c[keep],d,y,phase)
                for curved in (False,True):
                    block=prefix+"."+phase+(".curve" if curved else ".linear")
                    q=estimates(c,x,z,d,p.series(y)[phase],g,u,v,curved)
                    records.update({block+"."+k:s for k,s in q.items()})
    check(len(records)==168,"portion family")
    p.st.correct(list(records.values()),"holm")
    print("FAMILY",len(records),sum(v["holm"]<.05 for v in records.values()))
    for k,v in records.items():
        if k.endswith((".yes_high",".gap")) or v["holm"]<.05 or (
                ".change.linear." in k and not k.endswith("_delta")):
            print("DOSE",k,p.nums(v["beta"],*v["ci"],v["p"],v["holm"],*v["jack"],*v["range"]))
    p.write(__file__,dict(meta=meta,rows=records),["pe_pair_roles","pe_sizes"])


if __name__=="__main__":
    main()
