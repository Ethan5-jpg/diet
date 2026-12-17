"""Household-held-out comparison of the seven nonempty panels of R, B, E.

Keep all seven lower-order marker terms in a common ridge model. Compare
their incremental separate interactions, three parallel interactions, and
a single marker chosen in training families. Also compare actual prediction
errors, paired within family. PE and the food question were previously
selected, so these are internal checks, not independent outcome validation.
"""
from collections import Counter
import pe_core as p
import pe_lipids as lip
import pe_generalization as gen
import pe_cooked as ck
import pe_stats as st
import numpy as np
from inventory import check

PANELS=("R","B","E","RB","RE","BE","T")
SEED=623734
DRAWS=4999


def markers(a):
    cols=np.column_stack([a[:,0],a[:,1],a[:,2],a[:,0]+a[:,1],
                          a[:,0]+a[:,2],a[:,1]+a[:,2],a.sum(1)])
    return np.log1p(cols/.0001)


def inputs(r):
    q=np.log1p(ck.codes(r.t)[ck.COOK])
    ok=np.isfinite(q)
    z=markers(r.raw[r.sel][ok])
    c=np.c_[r.c[:,:-3],r.t[p.pa.risk.SIZE].to_numpy(float)]
    v=lip.panels(r)
    check(len(z)==124 and np.allclose(z[:,6],r.a.raw[r.sel,3][ok]),"common panel")
    return c[ok],q[ok],r.d[ok],z,p.groups(r.g[ok]),dict(PE=v["PE"][ok],mol=v["pe_36:3"][ok])


def losses(c,x,d,z,g,y):
    items=(*PANELS,"parallel","selected")
    record={str(a):{k:np.full((len(gen.sc.SEEDS),len(x),3),np.nan) for k in items}
            for a in gen.PENALTIES}
    selected=Counter()
    for i,seed in enumerate(gen.sc.SEEDS):
        fold=gen.cv.folds(g,seed)
        for j in range(gen.cv.FOLDS):
            tr=fold!=j
            check(not set(g[tr])&set(g[~tr]),"no families shared")
            q=gen.cv.scale(np.c_[x,z],tr)
            food=q[:,0]
            m=q[:,1:]
            base=np.c_[c,d,food,food*d,m,m*d[:,None],m*food[:,None]]
            term=m*(food*d)[:,None]
            ranks=[gen.ps.rank(base,term[:,[k]],y,tr,g) for k in range(len(PANELS))]
            winner=PANELS[int(np.argmax(ranks))]
            selected[winner]+=1
            for a in gen.PENALTIES:
                dest=record[str(a)]
                for k,name in enumerate(PANELS):
                    dest[name][i,~tr]=gen.ps.compare(base,term[:,[k]],y,tr,a)
                dest["parallel"][i,~tr]=gen.ps.compare(base,term[:,:3],y,tr,a)
                dest["selected"][i,~tr]=dest[winner][i,~tr]
    return record,dict(selected)


def report(record,g):
    names=list(record)
    v=np.stack([record[k] for k in names],axis=-1)
    check(np.isfinite(v).all() and np.allclose(v[:,:,:2],v[:,:,:2,:1]),"identical lower errors")
    # Loss columns: mean-only, common lower model, then each added model.
    a=np.concatenate([v[:,:,:2,0],v[:,:,2,:]],axis=2)
    group=np.zeros((g.max()+1,a.shape[2]))
    np.add.at(group,g,a.sum(0))
    rng=np.random.default_rng(SEED)
    samples=rng.multinomial(len(group),np.ones(len(group))/len(group),size=DRAWS)@group
    point=group.sum(0)
    observations={}
    draws={}
    def compare(k,i,j):
        observations[k]=float(100*(1-point[i]/point[j]))
        draws[k]=100*(1-samples[:,i]/samples[:,j])
    compare("base.mean",1,0)
    wins={}
    for i,name in enumerate(names,2):
        compare(name+".gain",i,1)
        compare(name+".mean",i,0)
        wins[name]=int(np.sum(a[:,:,i].sum(1)<a[:,:,1].sum(1)))
        if name!="T":
            compare("T.vs."+name,names.index("T")+2,i)
    rows=st.summarize(np.column_stack(list(draws.values())),np.array(list(observations.values())),
                      list(observations))
    return dict(rows=rows,wins=wins)


def main():
    p.prepare()
    p.result("pe_generalization")
    p.result("pe_specificity")
    c,x,d,z,g,targets=inputs(p.cohort())
    results={}
    for key,b in targets.items():
        for phase in ("change","conditioned"):
            a=p.precov(c,d,b,phase)
            y=p.series(b)[phase]
            raw,counts=losses(a,x,d,z,g,y)
            block=key+"."+phase
            print("CHOSEN",block,counts,flush=True)
            fit={k:report(v,g) for k,v in raw.items()}
            results[block]=dict(fit=fit,chosen=counts)
            for penalty,item in fit.items():
                for k,v in item["rows"].items():
                    if (penalty=="1.0" and (k.endswith(".gain") or
                        k in ("T.vs.E","T.vs.RE","T.vs.parallel","T.mean","base.mean"))) or (
                            penalty!="1.0" and k in ("T.gain","E.gain","T.vs.E")):
                        print("CV",block,penalty,k,item["wins"].get(k.split(".")[0],"-"),
                              p.nums(v["beta"],*v["ci"],*v["sim"]))
    p.write(__file__,dict(results=results,seed=SEED,seeds=gen.sc.SEEDS,draws=DRAWS,folds=gen.cv.FOLDS),
        ["pe_generalization","pe_specificity"])


if __name__=="__main__":
    main()
