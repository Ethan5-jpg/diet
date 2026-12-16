"""Refit the strict four-stage pathway under resampling of entire families.

Maintain date order and a fixed list of lipid assays. Fit plant and extended
food proxies, a gut projection and an out-of-fold serum direction in each
draw. Under the linear models the stool contrast includes both direct and
first-serum-dependent shifts of the stool distribution. This is an
intervention analogue, not identification of a biological intervention.
All contrasts are exploratory, including adjustment for predicted UPF.
    python -B profiles/serum_order_refit.py
"""
import os
import time
from pathlib import Path
import sweep as s
import serum_refit as h
import serum_foods as food
import serum_intervention as iv
import serum_forward as m
import serum_intervals as b
import numpy as np
import pandas as pd
from inventory import FAM, PID, WORK, check, sha, write
from paths import zscore, clipped

OUT=WORK/"serum_order_refit"
SEED=889727
DRAWS=1999
EXPOSURES=("plant","full","fiber_given_upf","upf_given_fiber","shared")
DESIGNS=("scheduled","survey","size")


def food_matrix(t,d,q,tr):
    left=d.loc[tr,[PID]].assign(question=q.loc[tr,"question"])
    roster=pd.concat([left,t[[PID,"question"]]],verify_integrity=True)
    other=food.nonplant(roster)
    base=pd.concat([m.e.predictors(q.loc[tr]),m.e.predictors(t)],verify_integrity=True)
    check(other.index.equals(base.index) and other.index.equals(roster.index),"correspondence")
    w=np.column_stack([base.to_numpy(float),other.to_numpy(float)])
    return w[:len(left)],d.loc[tr,["fiber","upf"]].to_numpy(float),w[len(left):]


def calibrated(src,ids):
    v,y,test=src
    res=[]
    for a in y.T:
        use=ids[np.isfinite(a[ids])]
        check(len(use)>50,"questionnaire training")
        res.append(food.model(v[use],a[use],test)[0])
    return np.column_stack(res)


def prepare():
    inputs=h.prepare()
    panel,_,_,parts=m.locked()
    v=iv.a.enrich(panel.loc[m.selected(panel)])
    check(v[iv.a.SIZE].notna().all().all(),"strict covariates")
    d,q,tr=parts[:3]
    src=food_matrix(v,d,q,tr)
    z,_,stamp=food.prepare(v,parts)
    check(stamp==s.get(food.OUT/"estimates.json")["model"],"questionnaire replay")
    check(np.allclose(z[["full_fiber","full_upf"]],calibrated(src,np.arange(len(src[0])))),
          "extended survey")
    check(np.allclose(v[["x_predicted","micro","serum0","serum1"]],inputs[-1]),"target rows")
    take=iv.strict(v).to_numpy(bool)
    h0=v.loc[take]
    g,fam=pd.factorize(h0[FAM])
    check(len(fam)>m.MIN and g.min()==0,"strict sample")
    designs={k:iv.design(h0,k) for k in DESIGNS}
    return inputs,src,take,g,designs


def effects(c,x,u,y):
    l,y1=y.T
    p=iv.paths(c,x,l,u,y1)
    a=iv.fit(c,x,y=u)[-1]
    p["follow"]=a*p["later_b"]
    p["prior"]=a*p["prior_b"]
    p["change"]=p["follow"]-p["prior"]
    check(np.isclose(p["stool_combined"],a*p["adjusted_b"]),"stool decomposition")
    return {k:p[k] for k in ("follow","prior","total","stool_alone","sequential","stool_combined","change")}


def scenarios(designs,v):
    plant,fiber,upf,u=zscore(clipped(v[:,:4])).T
    y=m.scaled(v[:,4:])
    shared=zscore(fiber-upf)
    out={}
    for key,c in designs.items():
        for label,x,extra in zip(EXPOSURES,[plant,fiber,fiber,upf,shared],
                                 [None,None,upf,fiber,None],strict=True):
            design=c if extra is None else np.column_stack([c,extra])
            page=effects(design,x,u,y)
            out.update({key+"."+label+"."+k:z for k,z in page.items()})
        for label in ("follow","stool_combined"):
            out[key+".full_minus_plant."+label]=(out[key+".full."+label]-out[key+".plant."+label])
    return out


def one(prep,rep):
    inputs,src,take,g,designs=prep
    groups,survey,train,fold,serum,allg,_,ref=inputs
    rng=np.random.default_rng(np.random.SeedSequence([SEED,rep])) if rep else None
    iq,im=h.indices(groups,rng)
    it,=h.indices([g],rng)
    plant=h.survey_fit(*survey,iq)
    full=calibrated(src,iq)
    oof,micro=h.j.project(train,fold,im,len(allg))
    y,flat=h.serum_fit(*serum,im,train[-1][:,0],oof)
    if not rep:
        check(np.allclose(ref,np.column_stack([plant,micro,y]),atol=1.e-7),"all directions")
    v=np.column_stack([plant,full,micro,y])[take]
    return scenarios({k:u[it] for k,u in designs.items()},v[it]),flat


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=h.OUT/"estimates.json"
    ivfile=iv.OUT/"estimates.json"
    foods=food.OUT/"estimates.json"
    for script,path in ((h,parent),(iv,ivfile),(food,foods)):
        check(s.get(path)["code"]==sha(Path(script.__file__)),"input script")
    prep=prepare()
    point,_=one(prep,0)
    g=prep[-2]
    for label in DESIGNS:
        old=s.get(ivfile)["models"][label]
        check(old["n"]==len(g) and old["nf"]==g.max()+1,"strict samples")
        for k in ("stool_alone","sequential","total","stool_combined"):
            check(np.isclose(old["stats"][k]["value"],point[label+".plant."+k]),"order replay")
    print("STRICT",len(g),g.max()+1,DRAWS,len(point))
    cube=np.empty((DRAWS,len(point)))
    count=0
    start=time.monotonic()
    for i in range(1,DRAWS+1):
        row,flat=one(prep,i)
        check(list(point)==list(row),"draw terms")
        cube[i-1]=list(row.values())
        count+=int(flat>0)
        if i in (1,10,DRAWS) or i%100==0:
            print("ITER",i,round(time.monotonic()-start,1))
    stats=b.summary(point,cube)
    for k,r in stats.items():
        if (k.endswith(".follow") or k.endswith(".stool_combined") or k.endswith(".change")):
            print(k,round(r["value"],6),np.round(r["limits"],6),r["positive"])
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),intervention=sha(ivfile),
                    foods=sha(foods),n=len(g),nf=int(g.max()+1),draws=DRAWS,
                    seed=SEED,flat=count,stats=stats))
    print("SERUM ORDER REFIT VERIFIED",sha(dest))


if __name__=="__main__":
    main()
