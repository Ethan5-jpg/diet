"""Refit the full pipeline under overlap weighting of serum follow-up.

Keep feature dictionaries, visit definitions, calendar window and clinical
transformations fixed. Resample the common discovery family pool, refit food,
stool and serum projections and recompute the early scores of the comparison
families. Resample returning and comparison families independently. Refit
both clinical and score-inclusive overlap models in every draw. Estimate the
weighted serum paths in the returning sample only. This exploratory target
is the part of the study population with overlap in measured characteristics.
    python -B profiles/serum_overlap_refit.py
"""
from pathlib import Path
import os
import time
import sweep as s
import serum_forward as m
import serum_refit as h
import serum_selection as sel
import serum_overlap as ow
import serum_intervention as iv
import serum_intervals as b
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from paths import clipped, zscore

OUT=WORK/"serum_overlap_refit"
DRAWS=1999
SEED=104907


def append_assays(test,earlier):
    first,second=np.split(test,2)
    # Duplicate the comparison input only to retain two equally sized
    # projection blocks. Only the first is used in selection modelling.
    return np.vstack([first,earlier,second,earlier])


def prepare():
    groups,survey,train,fold,serum,g,c,ref=h.prepare()
    panel,_,_,parts=m.locked()
    d,_,tr,_,_,fam,taxa,_,spec,fit=parts
    all_t=panel.loc[m.selected(panel)]
    take=iv.strict(all_t).to_numpy(bool)
    t=iv.a.enrich(all_t.loc[take]).dropna(subset=iv.a.SIZE)
    check(len(t)==take.sum() and np.allclose(all_t[["x_predicted","micro","serum0","serum1"]],ref),
          "assay alignment")
    v,n=sel.comparison(t,parts)
    check(not set(fam.loc[d.index[tr|fit]])&set(v[FAM]) and
          not set(t[FAM])&set(v[FAM]),"comparison overlap")
    z,zv,ends=sel.features(t,v)
    z,zv=z[:,:ends[2]],zv[:,:ends[2]]
    design={key:iv.design(t,key) for key in ("scheduled","size")}
    gt=pd.factorize(t[FAM])[0]
    gv=pd.factorize(v[FAM])[0]
    survey=(*survey[:2],np.vstack([survey[2],m.e.predictors(v).to_numpy(float)]))
    ab,index=m.stool(v,taxa)
    check(index.equals(v.index),"comparison gut")
    logs=np.ascontiguousarray(np.column_stack([train[0],np.log(ab.T+h.EPS)]))
    train=(logs,*train[1:])
    columns=spec[("lipid","fiber")][0]
    early=m.paired(v.assign(y1=pd.NaT),columns)[0][columns].to_numpy(float)
    serum=(serum[0],append_assays(serum[1],early),*serum[2:])
    reference=(ref[take],v[["x_predicted","micro","serum0"]].to_numpy(float))
    return (groups,survey,train,fold,serum,take,reference,z,zv,design,gt,gv)


def evaluate(t,v,c,z,zv):
    # Early assay scores for balancing must be on a shared scale.
    allscores=zscore(clipped(np.vstack([t[:,:3],v])))
    w,u,mass=ow.overlap(z,zv)
    a=np.column_stack([z,allscores[:len(t)]])
    d=np.column_stack([zv,allscores[len(t):]])
    w1,u1,mass1=ow.overlap(a,d)
    out={"clinical_ess":1./(w@w),"scores_ess":1./(w1@w1),
         "max_gap":np.abs(w1@a-u1@d).max()}
    data=np.column_stack([zscore(clipped(t[:,:2])),m.scaled(t[:,2:])])
    for name,weights in (("unweighted",np.ones(len(t))/len(t)),("clinical",w),("scores",w1)):
        for spec,design in c.items():
            row=sel.stats(design,data,weights)
            out.update({name+"."+spec+"."+k:val for k,val in row.items()})
    for key in ("follow","both","outcome","change"):
        out["difference."+key]=out["scores.scheduled."+key]-out["unweighted.scheduled."+key]
    return out


def one(prep,rep):
    groups,survey,train,fold,serum,take,ref,z,zv,design,gt,gv=prep
    rng=np.random.default_rng(np.random.SeedSequence([SEED,rep])) if rep else None
    iq,im=h.indices(groups,rng)
    it,=h.indices([gt],rng)
    iv1,=h.indices([gv],rng)
    x=h.survey_fit(*survey,iq)
    oof,micro=h.j.project(train,fold,im,len(take)+len(gv))
    y,flat=h.serum_fit(*serum,im,train[-1][:,0],oof)
    panel=np.column_stack([x,micro,y])
    t=panel[:len(take)][take]
    v=panel[len(take):,:3]
    if rep==0:
        check(np.allclose(ref[0],t) and np.allclose(ref[1],v),"all projections")
    c={k:u[it] for k,u in design.items()}
    return evaluate(t[it],v[iv1],c,z[it],zv[iv1]),flat


def run(prep,old,draws=DRAWS):
    point,_=one(prep,0)
    for name in ("clinical","scores"):
        for k in ("follow","outcome","both","prior","change"):
            check(np.isclose(point[name+".scheduled."+k],old[name+"."+k]["value"]),"frozen path")
    cube=np.empty((draws,len(point)))
    count=0
    start=time.monotonic()
    for j in range(draws):
        row,n=one(prep,j+1)
        cube[j]=list(row.values())
        count+=int(n>0)
        if draws>=250 and (j in (0,9,draws-1) or (j+1)%100==0):
            print("DRAW",j+1,round(time.monotonic()-start,2))
    return b.summary(point,cube),count


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=ow.OUT/"estimates.json"
    other=h.OUT/"estimates.json"
    old=s.get(parent)
    check(old["code"]==sha(Path(ow.__file__)) and s.get(other)["code"]==sha(Path(h.__file__)),
          "weight and refit references")
    prep=prepare()
    gt,gv=prep[-2:]
    check([len(gt),int(gt.max()+1),len(gv),int(gv.max()+1)]==
          old["size"][:2]+old["size"][-2:],"family counts")
    print("COHORT",old["size"],DRAWS)
    rows,count=run(prep,old["rows"])
    for k,r in rows.items():
        print(k,round(r["value"],6),np.round(r["limits"],6),r["positive"])
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),refit=sha(other),size=old["size"],
                    seed=SEED,draws=DRAWS,rows=rows,flat=count))
    print("SERUM OVERLAP REFIT VERIFIED",sha(dest))


if __name__=="__main__":
    main()
