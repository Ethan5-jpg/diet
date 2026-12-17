"""Decompose a fixed-total substitution, preserving the overall coefficient.

With U = vegetable plus grain density and Z = the remaining non-grain sources,
regress M on U, Z and all K grains. For component j, project Xj on U, Z and
total grain. The j-th projection slope times its substitution slope contributes
to the aggregate slope, exactly. These are sample projections, not fractions
of a causal effect. The projection weights need not be positive.
"""
from itertools import combinations
import gbase as g
from gbase import p,DAY,PID,check
import numpy as np
import pandas as pd

FIXED=("fruit","nuts","other")


def matrix(t,d,ev,names,labels=None):
    ref=d.sort_values([PID,"date"]).set_index(DAY)
    groups=ev.group if labels is None else labels
    cols=["veg",*names,*FIXED]
    check(groups.isin(cols).all() and len(set(cols))==len(cols),"complete partition")
    u=ev.groupby(DAY+[groups.rename("source")]).fiber.sum().unstack(fill_value=0.)
    v=u.reindex(index=ref.index,columns=cols,fill_value=0.)
    check(np.allclose(v.sum(1),ref.fiber_g),"all fiber grams")
    den=v.div(ref.energy_kcal,axis=0)*1000.
    out=den.groupby(level=PID).mean().reindex(t.index)
    check(np.allclose(out.sum(1),ref.density.groupby(level=PID).mean().reindex(t.index))
          and np.isfinite(out).all().all(),"all fiber density")
    return out.to_numpy(float),den


def pooled(x):
    return np.c_[x[:,0],x[:,1:-3].sum(1),x[:,-3:]]


def replace(x):
    return np.c_[x[:,:-3].sum(1),x[:,-3:]],x[:,1:-3]


def estimates(c,gid,x,m,names):
    z,foods=replace(x)
    y=foods.sum(1)
    core=np.c_[c,z]
    b,u,w,*_=p.st.fit(core,foods,m,gid)
    broad,inf,weight,*_=p.st.fit(core,y[:,None],m,gid)
    share=weight[0]@foods
    check(np.isclose(share.sum(),1) and np.isclose(share@b,broad[0]),"exact projection")
    row=p.st.interval(broad[0],inf[:,0])
    d={}
    for j,key in enumerate(names):
        a=p.st.interval(b[j],u[:,j])
        # Holding the observed exposure distribution fixed.
        a.update(projection=float(share[j]),part=float(share[j]*b[j]),
                 maximum=float(np.abs(w[j]).max()/np.linalg.norm(w[j])))
        d[key]=a
    diffs={names[i]+"-"+names[j]:p.st.interval(b[i]-b[j],u[:,i]-u[:,j])
           for i,j in combinations(range(len(names)),2)}
    same=p.st.wald(b[1:]-b[0],u[:,1:]-u[:,[0]])
    return dict(broad=row,swap=d,difference=diffs,equal=same)


def combine(samples,field):
    rows=[{k+"."+j:r for j,z in v.items() for k,r in z[field].items()} for v in samples]
    return g.panel.combine(rows)


def contributions(samples,names):
    ans={}
    for j in g.SPECIES:
        w=1/np.square([v[j]["broad"]["se"] for v in samples])
        w=w/w.sum()
        total=w@[v[j]["broad"]["beta"] for v in samples]
        parts={k:float(w@[v[j]["swap"][k]["part"] for v in samples]) for k in names}
        check(np.isclose(total,sum(parts.values())),"pooled contributions")
        ans[j]=dict(overall=float(total),parts=parts)
    return ans


def two_visits():
    t,q,gid,c,dy=g.gr.ln.paired()
    days=g.rec.da.daily(t)
    a=p.io.s.joined()
    ab,names=p.io.s.abundance(a)
    i=a.index.get_indexer(t.index)
    check((i>=0).all(),"paired stool sample")
    raw=[ab[i],g.gr.ln.sh.track.second(t,names)]
    m0,m1=[g.logeb(v,names) for v in raw]
    check(np.allclose(p.io.dosage(m1-m0),dy[:,[5,4]]),"taxon alignment")
    v0,v1=[days.loc[days.research_stage.eq(stage)] for stage in (p.co.FIRST,p.co.AWAY)]
    check((v0.date<v0[PID].map(t.gut_date)).all() and
          (v1.date<v1[PID].map(t.r_gut_date)).all() and
          (v1.date>v1[PID].map(t.gut_date)).all(),"pre-stool order")
    return t,gid,c,(v0,v1),(m0,m1),raw,names
