"""Post-selection stress tests for the phosphatidylethanolamine (PE) mean.

Use the full common-covariate design of class_shift. Resample whole
families, refit each food calibration on external training families,
and recompute standardizations, the within-group interaction, and the
corresponding mediated interaction via the same three-taxon measure.
The assay scaling recipe is held fixed. Simultaneous intervals only
cover the prespecified subset in this follow-up, not discovery.
"""
import study_io as io
import class_shift as cs
import panels as pa
import lysope_detail as ld
import lysope_specificity as lp
import interaction_stats as st
import decompose as de
import serum_cohort as co
import serum_refit as h
import lipid_sets
import numpy as np
import pandas as pd
from inventory import FAM,check
from paths import orthogonal

SEED=517729
DRAWS=1999


def slopes(c,x,z,d,target,early=None):
    # In both regressions allow the early-outcome slope to vary if conditioning.
    design=np.c_[c,d] if early is None else np.c_[c,d,d*early]
    q=orthogonal(design)
    mat=np.c_[x,x*d,z,z*d,x*z,x*z*d,target]
    r=mat-q@(q.T@mat)
    first=de.coefficients(r[:,:2],r[:,2])
    b=de.coefficients(r[:,:6],r[:,6])
    out={"gap":b[5]}
    for name,i in (("stable",0),("changed",1)):
        a=first[0]+i*first[1]
        u,v,w=b[::2]+i*b[1::2]
        out.update({name+"_a":a,name+"_product":w,name+"_mediated":a*w,
                    name+"_mid":a*v})
        for k,j in zip(("q25","q75"),np.quantile(z,[.25,.75]),strict=True):
            out[name+"_"+k]=u+j*w
    out["mediated_gap"]=out["changed_mediated"]-out["stable_mediated"]
    return out


def scale(y):
    return (y-y.mean(0))/y[:,1].std(ddof=1)


def batch(c,x,z,d,y):
    out={}
    for k,(cov,target,early) in cs.clock(c,scale(y)).items():
        q=slopes(cov,x,z,d,target,early)
        out.update({k+"."+name:v for name,v in q.items()})
    for name in ("gap","mediated_gap"):
        check(np.isclose(out["follow."+name]-out["prior."+name],out["change."+name]),"linearity")
    return out


def stress(a,t,parts,waves,pair):
    recipe=parts[-2][("lipid","fiber")]
    names,limits,_,_=recipe
    pe=np.array([lipid_sets.species(k)=="pe" for k in names])
    check(pe.sum()==5,"PE membership")
    ok,d=cs.restrict(t)
    ok&=np.isfinite(pair).all(1)
    x,_,_,z=io.dosage(a.raw).T
    c=a.controls["full"]
    out={}
    def fit(sel,y,modifier=z):
        u,v=x[sel],modifier[sel]
        g=pd.factorize(a.groups[sel])[0]
        v0,v1=scale(y[sel]).T
        m=lp.moderation(c[sel],u,v,v1-v0,g,d[sel])
        return dict(n=int(sel.sum()),changed=int(d[sel].sum()),**m)
    raw=[q.loc[t.index,names].to_numpy(float) for q in waves]
    obs=np.isfinite(raw[0])&np.isfinite(raw[1])
    w=np.stack([io.s.scale_apply(u,limits)[0] for u in raw],axis=1)
    for j in np.flatnonzero(pe):
        col=pe.copy()
        col[j]=False
        y=cs.averages(w,obs,col)
        out["omit_"+names[j]]=fit(ok&np.isfinite(y).all(1),y)
    for key,mask in dict(complete=obs[:,pe].all(1),subset02=t[co.STABLE].isin([0,2]),
                         lead30=(t.gut_date-t.question).dt.days.ge(30),
                         no_lipid_record=t.rx_lipids.eq(0),all_food=t.nfood.eq(len(co.FOODS)),
                         lag18_30=(t.y1-t.gut_date).dt.days.between(548,913)).items():
        sel=ok&np.asarray(mask)
        if min(d[sel].sum(),len(d[sel])-d[sel].sum())>=25:
            out[key]=fit(sel,pair)
    # Compare separate flanking-stool three-way terms using the same people.
    sel=ok&t.gut2_date.gt(t.y1).to_numpy()
    mat,ids=pa.sf.stool(t.loc[sel],parts[6],co.AWAY)
    check(ids.equals(t.index[sel]),"post-outcome stool")
    z2=io.dosage(ld.markers(mat,parts[6])["triad"])
    z1=io.dosage(a.raw[sel,3])
    v0,v1=scale(pair[sel]).T
    u=io.dosage(a.raw[sel,0])
    g=pd.factorize(a.groups[sel])[0]
    dev=d[sel]
    level=[]
    for v in (z1,z2):
        b,r,*_=st.fit(np.c_[c[sel],dev,u,v,u*v,dev*u,dev*v],(dev*v*u)[:,None],v1-v0,g)
        level.append((b[0],r[:,0]))
    (f,s),(p,r)=level
    time=dict(n=int(sel.sum()),first=st.interval(f,s),post=st.interval(p,r),
              contrast=st.interval(f-p,s-r))
    return dict(rows=out,timing=time)


def prepare():
    a,t,(_,waves,_,parts),_=pa.serum()
    y=cs.panels(t,waves,parts[-2][("lipid","fiber")])[0]["pe"]
    detail=stress(a,t,parts,waves,y)
    d,q,tr,_,_,family=parts[:6]
    check(not set(family.loc[d.index[tr]])&set(t[FAM]),"diet training overlap")
    train=pd.factorize(family.loc[d.index[tr]])[0]
    v,b,w=ld.foods.food_matrix(t,d,q,tr)
    width=lp.ex.predictors(t).shape[1]
    ok,hist=cs.restrict(t)
    ok&=np.isfinite(y).all(1)
    def draw(rng):
        ix,=h.indices([train],rng)
        it,=h.indices([a.groups],rng)
        keep=ok[it]
        selected=it[keep]
        z=io.dosage(a.raw[it,3])[keep]
        ans={}
        for key,n in (("plant",width),("extended",v.shape[1])):
            raw=lp.foods.model(v[ix,:n],b[ix,0],w[:,:n])[0]
            x=io.dosage(raw[it])[keep]
            res=batch(a.controls["full"][selected],x,z,hist[selected],y[selected])
            ans.update({key+"."+k:val for k,val in res.items()})
        for k in ("prior","follow","change","conditioned"):
            ans["difference."+k+".gap"]=ans["plant."+k+".gap"]-ans["extended."+k+".gap"]
        return ans
    return draw,detail


def main():
    io.preflight()
    prior=io.result("class_shift")["rows"]
    draw,detail=prepare()
    pt=draw(None)
    for label in ("plant","extended"):
        for stage in ("prior","follow","change","conditioned"):
            key=label+"."+stage
            check(np.isclose(pt[key+".gap"],prior["pe.full."+key]["gap"]["beta"]),"reproduction")
    for k,row in detail["rows"].items():
        print(k,row["n"],row["changed"],*(round(row["gap"][j],6) for j in ("beta","p")))
    print("CLOCK",detail["timing"],flush=True)
    focus=[k for k in pt if k.endswith((".gap",".mediated_gap"))]
    reps=[]
    for i in range(1,DRAWS+1):
        reps.append(draw(np.random.default_rng(np.random.SeedSequence([SEED,i]))))
        if i%250==0:
            print("DRAW",i,flush=True)
    result=de.summary(pt,reps,focus)
    for k,r in result["rows"].items():
        if k in focus or k.startswith("plant.change."):
            print(k,*[round(v,6) for v in (r["value"],*r["ci"],*r.get("sim",[]))])
    io.save(__file__,dict(seed=SEED,detail=detail,**result),
            ["panels.py","interaction_stats.py","class_shift.py","lysope_detail.py",
             "lysope_specificity.py","decompose.py"],["class_shift"])


if __name__=="__main__":
    main()
