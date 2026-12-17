"""Strict longitudinal validation of effect modification on the first path.

Rebuild the family-separated 690-person panel from serum_shared_score.
Both diaries precede their own stool and the first stool precedes every
second-diary day. Test if the initial diversity or triad modifies the
diet change association with microbial score change. Also test whether
the triad itself tracks fiber. No multiplication across different cohorts.
"""
import study_io as io
import panels as pa
import interaction_stats as st
import decompose as de
import serum_shared_score as sh
import serum_refit as h
import serum_cohort as co
import serum_exposure as ex
import resampling as rr
import numpy as np
import pandas as pd
from inventory import FAM,check
from paths import clipped,orthogonal
from scores import EPS,confounders

SEED=671471
DRAWS=1999


def prepare():
    panel,_,_,parts=pa.sf.locked()
    d,q,tr,_,_,family,taxa,_,_,fit=parts
    allowed=d.r_ordered.eq(True)&~co.excluded(d,panel,family)
    v=sh.track.rpt.visits(d.loc[allowed].copy()).dropna(subset=sh.ch.EXTRA)
    g,ids=pd.factorize(family.loc[v.index])
    check(len(v)==690 and len(ids)==659 and v["last"].lt(v.gut_date).all() and
          v.gut_date.lt(v.r_first).all() and v.r_last.lt(v.r_gut_date).all(),"diary sequence")
    excluded=co.excluded(d,v,family)
    fit=fit&~excluded
    tr=tr&~excluded
    u=d.loc[fit]
    check(not set(family.loc[u.index])&set(ids) and not set(panel[FAM])&set(ids),"family exclusions")
    ab,names=io.s.abundance(d)
    check(taxa==names,"taxonomy")
    pre=ab[d.index.get_indexer(v.index)]
    post=sh.track.second(v,taxa)
    cols=len(u)+np.arange(2*len(v))
    logs=np.ascontiguousarray(np.log(np.vstack([ab[fit],pre,post])+EPS).T)
    obs=np.ascontiguousarray((ab[fit]>0).T,dtype=np.float32)
    train=logs,obs,confounders(u,np.ones(len(u),bool)),u[["fiber"]].to_numpy(float)
    groups=pd.factorize(family.loc[u.index])[0]
    m1,m2=[io.gut_axes(w,taxa,np.zeros(len(w)))[:,1:] for w in (pre,post)]
    shift=np.column_stack([v[sh.track.SHIFT],v.role.eq("reserved"),v.role.eq("outside"),
                           (v.gut_date-v["last"]).dt.days/30,(v.r_gut_date-v.r_last).dt.days/30])
    base=np.column_stack([confounders(v,np.ones(len(v),bool)),shift])
    diet=v[["fiber","r_fiber",*sh.ch.EXTRA]].to_numpy(float)
    # Use first-visit training diaries from unrelated families for both proxy waves.
    recipe=ex.models(d,q,tr)["predicted"]
    q1=q.loc[v.index]
    q2=co.survey(v,co.AWAY)
    enabled=(v.gut_date-q1.question).dt.days.between(1,co.PRE_DAYS)&v.gut_date.lt(q2.question)
    x1=ex.predict(q1,recipe).where(enabled)
    x2=ex.predict(q2,recipe).where(enabled)
    meta=dict(n=len(v),nf=len(ids),training=len(u),survey=int(tr.sum()),
              median_days=float((v.r_gut_date-v.gut_date).dt.days.median()),
              validation={k:ex.metrics(v.assign(**{FAM:family.loc[v.index]}),x,y)
                          for k,x,y in (("first",x1,v.fiber),("last",x2,v.r_fiber),
                                        ("difference",x2-x1,v.r_fiber-v.fiber))})
    def predict(rng):
        j,=h.indices([groups],rng)
        return rr.ridge(*train,j,cols)[0][:,0].reshape(2,-1).T
    return g,base,diet,m1,m2,meta,predict


def products(c,xold,x,yold,y,mods,g=None):
    out={}
    for name,z in mods.items():
        base=np.c_[c,xold,xold*z]
        if not np.allclose(yold,z):
            base=np.c_[base,yold]
        if g is None:
            v=np.column_stack([x,z,x*z,y])
            q=orthogonal(base)
            r=v-q@(q.T@v)
            b=de.coefficients(r[:,:3],r[:,3])
            out[name]=b[-1]
        else:
            out[name]=st.product(base,x,z,y,g,draws=9999,seed=SEED)
    return out


def arrays(base,diet,earlier,later,score):
    c=np.column_stack([base,clipped(diet[:,2:])])
    xold,xnew=io.dosage(diet[:,:2]).T
    delta=io.dosage(diet[:,1]-diet[:,0])
    old=io.dosage(np.c_[score[:,0],earlier])
    diff=io.dosage(np.c_[score[:,1]-score[:,0],later-earlier])
    new=io.dosage(np.c_[score[:,1],later])
    return c,xold,xnew,delta,old,diff,new


def point(base,diet,earlier,later,score):
    c,xold,xnew,dx,first,dy,last=arrays(base,diet,earlier,later,score)
    mods={"shannon":first[:,1],"three":first[:,2]}
    out={}
    q=orthogonal(c)
    r=dx-q@(q.T@dx)
    for j,name in enumerate(io.MARKERS):
        out[name+".track"]=float(r@dy[:,j]/(r@r))
        for key,val in products(c,xold,dx,first[:,j],dy[:,j],mods).items():
            out[name+"."+key]=val
    return out


def main():
    io.preflight()
    io.result("primary")
    g,base,diet,m1,m2,meta,predict=prepare()
    print("PANEL",meta,flush=True)
    score=predict(None)
    center=point(base,diet,m1,m2,score)
    old=sh.changes(base,diet,score.T.ravel())
    check(np.isclose(old["other_foods"],center["score.track"]),"paired change")
    c,xold,xnew,dx,first,dy,last=arrays(base,diet,m1,m2,score)
    results={}
    for j,k in enumerate(io.MARKERS):
        mods={"shannon":first[:,1],"three":first[:,2]}
        for label,design,x,y in (("change",c,dx,dy[:,j]),("second",c,xnew,last[:,j]),
                                 ("basic",base,dx,dy[:,j])):
            for name,r in products(design,xold,x,first[:,j],y,mods,g).items():
                results[k+"."+name+"."+label]=r
                if label=="change":
                    check(np.isclose(r["beta"],center[k+"."+name]),"product replay")
    passed=int(st.correct(list(results.values()),"holm"))
    print("HOLM",len(results),passed,flush=True)
    samples=[]
    for i in range(1,DRAWS+1):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,i]))
        m=predict(rng)
        ix,=h.indices([g],rng)
        samples.append(point(base[ix],diet[ix],m1[ix],m2[ix],m[ix]))
        if i==1 or i%250==0 or i==DRAWS:
            print("DRAW",i,flush=True)
    terms=de.summary(center,samples,list(center))
    for k,v in terms["rows"].items():
        print(k,*[round(z,6) for z in (v["value"],*v["ci"],*v["sim"])])
    io.save(__file__,dict(seed=SEED,meta=meta,rows=results,tracking=old,terms=terms),
            ["interaction_stats.py","panels.py","decompose.py"],["primary"])


if __name__=="__main__":
    main()
