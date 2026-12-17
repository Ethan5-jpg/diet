"""Accounting for precision of the retrospective fiber contrast.

The earlier diary composition test suggested a timing-adjusted association.
Check the same entire family using restricted wild household t tests. For
the triad re-estimate effects in samples of families, then perturb both the
daily food sources and dietary energy within each sampled person.
"""
import pe_core as p
import pe_stats as st
import pe_grain_serum as serum
import pe_grains as gr
import pe_sources as src
import pe_records as rec
import pe_paths as path
import pe_wild as wild
import serum_refit as boot
import numpy as np
from inventory import check,PID,DAY

SEED=755797
DRAWS=1999


def controls(c,x,z,d):
    # Hold other interactions fixed, including those with total G+V.
    v=np.c_[x[:,0]+x[:,1],x[:,2:]]
    return np.c_[c,v,v*z[:,None],v*d[:,None],v*(z*d)[:,None]]


def family(args,old,draws=wild.DRAWS):
    c,d,g,src,z,y,prior,extra=args
    full=np.isfinite(d)
    rng=np.random.default_rng(SEED)
    signs=2*rng.integers(0,2,size=(draws,int(g.max()+1)),dtype=np.int8)-1
    records={}
    maxima=np.zeros(draws)
    for label,v,sel,h in (("three",gr.three(src),full,c),("five",gr.broad(src),full,c),
        ("timing",gr.three(src),full,np.c_[c,extra]),("both",gr.three(src),np.isfinite(prior),c)):
        x=v[sel]
        if label=="both":
            x=np.c_[x,p.io.dosage(prior[sel])]
        gg,labels=p.pd.factorize(g[sel])
        a=d[sel]
        for k,name in enumerate(("triad",*p.LABELS)):
            m=p.io.dosage(z[sel,k])
            u=controls(h[sel],x,m,a)
            for mol,b in y.items():
                pair=p.scaled(b[sel])
                for phase in serum.CLOCK:
                    key=".".join((label,name,mol,phase))
                    row,t=wild.run(p.precov(u,a,pair,phase),x[:,1],a,m,p.series(pair)[phase],
                                   gg,signs[:,labels])
                    for w in ("beta","se"):
                        check(np.isclose(row[w],old[key]["swap"][w]),"same fixed-total hypothesis")
                    maxima=np.maximum(maxima,t)
                    records[key]=row
        print("SCOPE",label,len(records),flush=True)
    h=p.adjusted([a["wild"] for a in records.values()])
    for (key,a),value in zip(records.items(),h,strict=True):
        a["holm"]=float(value)
        a["maximum"]=float((1+np.sum(maxima>=abs(a["t"])-1.e-10))/(1+draws))
    return records


def diary(r,args):
    q=rec.da.daily(r.t)
    ok=rec.summaries(r.t,q).density.notna().to_numpy()
    t=r.t.loc[ok]
    a=q.loc[q.research_stage.eq(p.co.AWAY)&q[PID].isin(t.index)].sort_values([PID,"date"])
    e=rec.events(t,a)
    labels=src.categorize(e.category,src.GROUPS)
    v=e.groupby(DAY+[labels.rename("source")]).fiber.sum().unstack(fill_value=0.)
    h=a.set_index(DAY)
    v=v.reindex(index=h.index,columns=[*src.GROUPS,"remaining"],fill_value=0.)
    f=1000.*v.div(h.energy_kcal,axis=0)
    x=f[["veg"]].copy()
    x["grain"]=f.whole+f.bread+f.grains
    x["other"]=h.density-x.veg-x.grain
    x["kcal"]=h.energy_kcal
    by_id={k:w.to_numpy(float) for k,w in x.groupby(level=PID)}
    series=[by_id[i] for i in t.index]
    flat=np.array([v.mean(0) for v in series])
    check(np.allclose(flat[:,:3],gr.three(args[3])) and np.allclose(np.log(flat[:,3]),args[-1][:,0]),
          "measured daily composition")
    return series


def estimate(c,x,z,d,y):
    a=controls(c,x,z,d)
    v=st.residual(np.c_[a,z,z*d,d],np.c_[x[:,1,None]*np.c_[np.ones(len(x)),d,z,z*d],y])
    return float(path.solve(v[:,:4],v[:,4])[3])


def evaluate(args,days,rng=None,nested=False):
    c,d,g,_,raw,y,_,extra=args
    i,=boot.indices([g],rng)
    if nested:
        x=np.array([days[j][rng.integers(0,len(days[j]),len(days[j]))].mean(0) for j in i])
    else:
        x=np.array([days[j].mean(0) for j in i])
    d=d[i]
    z=p.io.dosage(raw[i,0])
    out={}
    # Keep the actual calendar start and number of observed diary days fixed.
    for label,h in (("three",c[i]),("timing",np.c_[c[i],np.log(x[:,3]),extra[i,1:]])):
        for mol,pair in y.items():
            b=p.scaled(pair[i])
            for phase in ("change","conditioned"):
                u=p.precov(h,d,b,phase)
                key=".".join((label,"triad",mol,phase))
                out[key]=estimate(u,x[:,:3],z,d,p.series(b)[phase])
    return out


def influence(args,days):
    c,d,g,_,z,y,_,extra=args
    x=np.array([v.mean(0) for v in days])[:,:3]
    a=p.io.dosage(z[:,0])
    b=p.series(p.scaled(y["PE"]))["change"]
    out={}
    for label,cols in (("none",[]),("energy",[0]),("length",[1]),("date",[2]),
                       ("no_energy",[1,2]),("no_length",[0,2]),("no_date",[0,1]),("all",[0,1,2])):
        h=np.c_[c,extra[:,cols]]
        val=estimate(h,x,a,d,b)
        u=[]
        for j in np.unique(g):
            mask=g!=j
            u.append(estimate(h[mask],x[mask],a[mask],d[mask],b[mask]))
        out[label]=dict(beta=val,lo=min(u),hi=max(u))
    return out


def main():
    p.prepare()
    anchor=p.result("pe_grain_serum")["rows"]
    r=p.cohort()
    args=serum.data(r)
    day=diary(r,args)
    tested=family(args,anchor)
    print("COUNT",len(tested),*[sum(z[k]<.05 for z in tested.values()) for k in ("maximum","holm")])
    point=evaluate(args,day)
    for key,a in tested.items():
        if key in point or a["maximum"]<.05:
            print("WILD",key,p.nums(a["beta"],a["wild"],a["maximum"],a["holm"]))
    check(all(np.isclose(tested[k]["beta"],v) for k,v in point.items()),"matched triad")
    effects=influence(args,day)
    for k,a in effects.items():
        print("DATES",k,p.nums(a["beta"],a["lo"],a["hi"]),flush=True)
    resampled={}
    for method,flag in (("household",False),("nested",True)):
        draws=[]
        for i in range(DRAWS):
            rng=np.random.default_rng(np.random.SeedSequence([SEED,i]))
            t=evaluate(args,day,rng,flag)
            draws.append([t[k] for k in point])
        out=st.summarize(np.array(draws),np.array(list(point.values())),list(point))
        for k,w in out.items():
            print("DAYS",method,k,p.nums(w["beta"],*w["ci"],*w["sim"]))
        resampled[method]=out
    p.write(__file__,dict(wild=tested,terms=effects,resampled=resampled,seed=SEED,draws=DRAWS,
                           wild_draws=wild.DRAWS),["pe_grain_serum"])


if __name__=="__main__":
    main()
