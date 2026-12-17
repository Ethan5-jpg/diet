"""Test an indirect route via the rest of the microbial community.

Fit a stool score for actual vegetable-fiber density, excluding the three
candidate effect modifiers. No PE result, serum family or double-diary family
is used in learning the score. Test tracking of observed dietary change in
690 other individuals before its PE associations. Jointly resample the diet
calibration and microbial training families and refit the scores in each draw.
"""
import pe_core as p
import pe_stats as st
import pe_cooked as ck
import pe_longitudinal as ln
import pe_vegetable as veg
import serum_refit as ext
import resampling as rr
import numpy as np
import pandas as pd
from inventory import check,PID
from scores import EPS,confounders
from paths import orthogonal

SEED=519135
DRAWS=1999


def lower(x,z,d):
    return np.c_[x,z,x*z,x*d,z*d,x*z*d]


def contrast(c,x,z,d,m,y):
    """Symmetric difference over X and per SD of Z of the modeled indirect term.

    Slopes a(z) and b(z) are linear in Z within each level of D. The average
    of indirect effects at X=-0.5 and +0.5 is therefore a(z)*b(z). Compare
    z=+1 with -1 and divide by two. No requirement that the observed reduced
    coefficient equals the sum of direct and modeled indirect coefficients.
    """
    q=orthogonal(np.c_[c,d])
    r=np.c_[lower(x,z,d),m,z*m,d*m,d*z*m,x*m,d*x*m,y]
    r-=q@(q.T@r)
    a=np.linalg.lstsq(r[:,:6],r[:,[6,-1]],rcond=1.e-10)
    b=np.linalg.lstsq(r[:,:-1],r[:,-1],rcond=1.e-10)
    check(a[2]==6 and b[2]==12,"nonaliased path")
    first=a[0][:,0]
    second=b[0]
    res=dict(reduced=float(a[0][5,1]),adjusted=float(second[5]))
    for i,name in enumerate(("no","yes")):
        ax,az=first[0]+i*first[3],first[2]+i*first[5]
        by,bz=second[6]+i*second[8],second[7]+i*second[9]
        low,high=(ax-az)*(by-bz),(ax+az)*(by+bz)
        val=(high-low)/2.
        check(np.isclose(val,ax*bz+az*by),"symmetry")
        res.update({name+"_"+k:float(v) for k,v in dict(a=ax,b=by,mid=ax*by,
                        low=low,high=high,modifier=val).items()})
    res["difference"]=res["yes_modifier"]-res["no_modifier"]
    return res


def learn(r):
    d,q,tr,_,_,family,taxa,_,_,fit=r.parts
    held=p.co.serum_dates()
    allow=d.r_ordered.eq(True)&~p.co.excluded(d,held,family)
    t=ln.sh.track.rpt.visits(d.loc[allow].copy()).dropna(subset=ln.sh.ch.EXTRA)
    train=fit&~p.co.excluded(d,t,family)
    u=d.loc[train]
    check(0<len(u)<=int(fit.sum()) and len(t)==690,"validation sets")
    fam=family.reindex(d.index)
    check(not set(fam[train])&(set(family.loc[held.index])|set(family.loc[t.index])),"score families")
    groups=pd.Index(fam[train|tr].unique())
    g1,g2=groups.get_indexer(fam[train]),groups.get_indexer(fam[tr])
    ab,names=p.io.s.abundance(d)
    check(names==taxa,"features")
    before=ab[d.index.get_indexer(t.index)]
    after=ln.sh.track.second(t,taxa)
    full=np.vstack([ab[train],r.ab[r.sel],before,after])
    selected=np.ones(len(taxa),bool)
    selected[p.panel_indices(taxa)]=False
    logs=np.ascontiguousarray(np.log(full[:,selected]+EPS).T)
    obs=np.ascontiguousarray((ab[train][:,selected]>0).T,dtype=np.float32)
    people=pd.concat([u,t])
    x0=veg.daily(people,p.co.FIRST).groupby(PID)[["density","vf"]].mean().reindex(people.index)
    x1=veg.daily(t,p.co.AWAY).groupby(PID)[["density","vf"]].mean().reindex(t.index)
    check(np.allclose(x0.density,people.fiber) and np.allclose(x1.density,t.r_fiber),"vegetable records")
    diet=x0.loc[u.index].to_numpy(float)
    c=confounders(u,np.ones(len(u),bool))
    ix=len(u)+np.arange(len(r.t)+2*len(t))
    form=p.ex.predictors(q.loc[tr]).to_numpy(float)
    test=p.ex.predictors(r.t).to_numpy(float)
    record=d.loc[tr,"fiber"].to_numpy(float)
    def project(rng=None):
        a,b=ext.indices([g1,g2],rng)
        x=ext.survey_fit(form,record,test,b)
        score,n=rr.ridge(logs,obs,c,diet,a,ix if rng is None else ix[:len(r.t)])
        return x,score,n
    x,m,n=project()
    check(m.shape==(len(ix),2) and np.allclose(x,r.t.x_predicted),"marker fit")
    now,later=np.split(m[len(r.t):],2)
    dx=p.io.dosage((x1-x0.loc[t.index]).to_numpy(float))
    dy=p.io.dosage(later-now)
    shift=np.c_[t[ln.sh.track.SHIFT],t.role.eq("reserved"),t.role.eq("outside"),
                (t.gut_date-t["last"]).dt.days/30,(t.r_gut_date-t.r_last).dt.days/30]
    design=np.c_[confounders(t,np.ones(len(t),bool)),shift,p.clipped(t[ln.sh.ch.EXTRA].to_numpy(float))]
    g=p.groups(family.loc[t.index])
    validation={}
    for j,a in enumerate(("fiber","veg")):
        for k,b in enumerate(("fiber","veg")):
            validation[a+"."+b]=st.test(design,dx[:,j],dy[:,k],g)[0]
    p.st.correct(list(validation.values()),"holm")
    return dict(ntrain=len(u),features=n,nvalidation=len(t),checks=validation),project


def evaluate(r,project,rng=None):
    x,markers,_=project(rng)
    ix,=ext.indices([r.g],rng)
    cook=np.log1p(ck.codes(r.t)[ck.COOK])
    out={}
    for label,w in (("fiber",x),("cooked",cook)):
        ids=ix[np.isfinite(w[ix])]
        y=p.scaled(r.y[ids])
        a=p.io.dosage(w[ids])
        d=r.d[ids]
        z=p.io.dosage(r.a.raw[r.sel,3][ids])
        for k in ("change","conditioned"):
            c=p.precov(r.c[ids],d,y,k)
            for j,name in enumerate(("fiber","veg")):
                m=p.io.dosage(markers[ids,j])
                row=contrast(c,a,z,d,m,p.series(y)[k])
                for tag,v in row.items():
                    out[".".join((label,name,k,tag))]=v
    return out


def main():
    p.prepare()
    p.result("pe_paths")
    p.result("pe_longitudinal")
    r=p.cohort()
    meta,project=learn(r)
    print("TRAIN",meta["ntrain"],meta["features"],meta["nvalidation"])
    for k,v in meta["checks"].items():
        print("TRACK",k,p.nums(v["beta"],*v["ci"],v["p"],v["holm"]),flush=True)
    base=evaluate(r,project)
    selected=[k for k in base if k.endswith((".difference",".yes_mid",".no_mid"))]
    draws=[]
    for j in range(DRAWS):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,j]))
        draws.append(evaluate(r,project,rng))
        if (j+1)%200==0:
            print("DRAW",j+1,flush=True)
    rows=st.summarize(np.array([[v[k] for k in selected] for v in draws]),
                      np.array([base[k] for k in selected]),selected)
    for k in selected:
        q=rows[k]
        key=k.rsplit(".",1)[0]
        print("PATH",k,p.nums(q["beta"],*q["ci"],*q["sim"],base[key+".reduced"],base[key+".adjusted"]))
    p.write(__file__,dict(meta=meta,base=base,estimates=rows,draws=DRAWS,seed=SEED),
            ["pe_paths","pe_longitudinal"])


if __name__=="__main__":
    main()
