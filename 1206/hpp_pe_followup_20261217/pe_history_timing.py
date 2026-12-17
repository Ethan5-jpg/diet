"""Within-history timing analysis with fixed cooked portions and abundances.

Compare early and post-blood stool using the same people and the same
units in both waves. Estimate separate fits and a joint model. The latter
can condition on consequences of the outcome. The later marker is a
time-order diagnostic and is never used to support prospective mediation.
"""
import pe_core as p
import pe_stool_pair as pair
import pe_portions as portions
import pe_stats as st
import numpy as np
from scipy.stats import t
from inventory import check

TERMS=("early","late","difference","joint_early","joint_late","joint_diff","joint_sum")
ROLES=("no","yes","gap")


def slopes(c,x,d,z,y,unit):
    """Each result is a high-minus-low difference of diet contrasts."""
    def fit(m):
        w=np.c_[c,x,d,x*d,m,m*d[:,None]]
        v=m*x[:,None]
        r=st.residual(w,np.c_[v,v*d[:,None],y])
        b,_,rank,_=np.linalg.lstsq(r[:,:-1],r[:,-1],rcond=1.e-10)
        check(rank==2*m.shape[1],"distinct interactions")
        a,gap=b.reshape(2,-1)
        return unit*np.stack([a,a+gap,gap])
    early,late=(fit(z[:,[i]])[:,0] for i in range(2))
    u,v=fit(z).T
    return np.column_stack([early,late,early-late,u,v,u-v,u+v])


def evaluate(c,x,d,z,y,g,unit):
    def one(i):
        return slopes(c[i],x[i],d[i],z[i],y[i],unit)
    n=int(g.max())+1
    b=one(np.ones(len(x),bool))
    drop=np.stack([one(g!=j) for j in range(n)])
    se=drop.std(0)*np.sqrt(n-1)
    check(np.isfinite(se).all() and se.min()>1.e-12,"delete-household variance")
    half=se*t.ppf(.975,n-1)
    prob=2*t.sf(np.abs(b/se),n-1)
    return {role+"."+name:dict(beta=float(b[i,j]),se=float(se[i,j]),p=float(prob[i,j]),
            ci=[float(b[i,j]-half[i,j]),float(b[i,j]+half[i,j])])
            for i,role in enumerate(ROLES) for j,name in enumerate(TERMS)}


def fixed(raw,source,anchor):
    lo,hi=np.quantile(source,[.01,.99])
    a=source.clip(lo,hi)
    check(np.min(anchor)>=lo and np.max(anchor)<=hi,"common physical values")
    return (raw.clip(lo,hi)-a.mean())/a.std(ddof=1), (anchor-a.mean())/a.std(ddof=1)


def main():
    p.prepare()
    series=p.result("pe_portions")["meta"]
    p.result("pe_stool_pair")
    p.result("pe_history_slopes")
    r=p.cohort()
    later_raw=pair.flank.late(r)
    u=r.raw[r.sel]
    a=np.log1p(pair.ck.codes(r.t)[pair.ck.COOK])
    before=np.isfinite(a)
    keep=before&np.isfinite(later_raw).all(1)
    d=r.d[keep]
    g=p.groups(r.g[keep])
    check(before.sum()==124 and keep.sum()==111 and d.sum()==55,"same paired households")
    x,points=fixed(a[keep],a[before],np.log1p(np.array([2.,4.])))
    outcomes=pair.lip.panels(r)["pe_36:3"]
    y=p.scaled(outcomes[before])[keep[before]]
    meta={}
    rows={}
    for label,idx in (("T",[0,1,2]),("RE",[0,2]),("E",[2])):
        raw=np.column_stack([np.log1p(m[:,idx].sum(1)/.0001) for m in (u,later_raw)])
        quartile=np.asarray(series["form."+label]["percent"])/100.
        z,levels=fixed(raw[keep],raw[before,0],np.log1p(quartile/.0001))
        cover=[portions.support(x,m,d,points,levels) for m in z.T]
        info=dict(cover=cover,cor=float(np.corrcoef(z.T)[0,1]))
        print("COVER",label,info["cor"],[sum(k["inside"]) for a in cover for k in a],flush=True)
        meta[label]=info
        unit=float(np.diff(points)[0]*np.diff(levels)[0])
        c=r.c[keep]
        for model,h in (("shared",c),("split",np.c_[c,c*d[:,None]])):
            for phase,target in p.series(y).items():
                prefix=".".join((label,model,phase))
                q=p.precov(h,d,y,phase)
                result=evaluate(q,x,d,z,target,g,unit)
                rows.update({prefix+"."+k:v for k,v in result.items()})
            for role in ROLES:
                for name in TERMS:
                    values=[rows[".".join((label,model,phase,role,name))]["beta"]
                       for phase in ("prior","follow","change")]
                    check(np.isclose(values[1]-values[0],values[2]),"time direction")
    contrasts=[v for k,v in rows.items() if k.split(".")[-1] in ("difference","joint_diff")]
    check(len(contrasts)==144 and len(rows)==504,"timing contrasts")
    p.st.correct(contrasts,"holm")
    print("FAMILY",len(contrasts),sum(v["holm"]<.05 for v in contrasts))
    for k,a in rows.items():
        axis,model,phase,role,term=k.split(".")
        if (a.get("holm",1)<.05 or (role=="yes" and
            ((axis=="T" and model=="shared") or phase=="conditioned"))):
            print("TIME",k,p.nums(a["beta"],*a["ci"],a["p"],a.get("holm",-1)))
    p.write(__file__,dict(meta=meta,rows=rows,n=len(g),nf=int(g.max()+1)),
        ["pe_portions","pe_stool_pair","pe_history_slopes"])


if __name__=="__main__":
    main()
