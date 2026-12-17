"""Test two ordered associations with a single, independently trained stool score.

Block every family with either repeat serum or eligible paired diaries from
questionnaire, gut and serum fitting. Check (1) paired change in recorded
fiber and paired change in the gut score and (2) the complete ordered
survey/stool/later-serum path, in separate family sets. Never multiply a
coefficient from one cohort by a coefficient from the other. Preserve the
same score definition in both checks during joint training resampling.
    python -B profiles/serum_shared_score.py
"""
import os
import time
from pathlib import Path
import sweep as s
import serum_forward as m
import serum_refit as h
import serum_change_score as ch
import serum_intervention as iv
import serum_intervals as b
import fiber_tracking as track
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from paths import clipped

OUT=WORK/"serum_shared_score"
SEED=103955
DRAWS=1999


def selection(groups,allow):
    ids=[np.flatnonzero(v) for v in allow]
    keys=[g[i] for g,i in zip(groups,ids,strict=True)]
    flat=np.concatenate(keys)
    check(flat.min()>=0,"training families")
    code=np.unique(flat)
    return ids,[np.searchsorted(code,k) for k in keys]


def prepare():
    inputs=h.prepare()
    groups,survey,train,fold,serum,g,c,ref=inputs
    panel,_,_,parts=m.locked()
    d,q,tr,_,_,fam,taxa,_,_,fit=parts
    old=panel.loc[m.selected(panel)]
    check(np.allclose(old[["x_predicted","micro","serum0","serum1"]],ref),"assay order")
    keep=iv.strict(old).to_numpy(bool)
    t=iv.a.enrich(old.loc[keep]).dropna(subset=iv.a.SIZE)
    check(len(t)==keep.sum(),"strict sample")
    gt=pd.factorize(t[FAM])[0]
    allowed=d.r_ordered.eq(True)&~m.co.excluded(d,panel,fam)
    v=track.rpt.visits(d.loc[allowed].copy()).dropna(subset=ch.EXTRA)
    gd=pd.factorize(fam.loc[v.index])[0]
    check(not set(fam.loc[panel.index])&set(fam.loc[v.index]),"evaluation overlap")
    excluded=m.co.excluded(d,v,fam)
    eligible=(tr|fit)&~excluded
    blockset=pd.concat([fam.loc[panel.index],fam.loc[v.index]])
    check(not set(fam.loc[d.index[eligible]])&set(blockset),"training overlap")
    who=fam.loc[d.index]
    pool=who[tr|fit].unique()
    for row,idx in zip(groups,[tr,fit],strict=True):
        check(np.array_equal(row,pd.Index(pool).get_indexer(who[idx])),"family alignment")
    ids,codes=selection(groups,[~excluded[tr].to_numpy(),~excluded[fit].to_numpy()])
    ab,names=s.abundance(d)
    check(names==taxa and v.index.isin(d.index).all(),"taxa")
    now=ab[d.index.get_indexer(v.index)]
    later=track.second(v,taxa)
    # Leave discovery entries untouched. Append two visits per person to
    # the prediction-only columns after the serum evaluation stools.
    logs=np.ascontiguousarray(np.column_stack([train[0],np.log(now.T+ch.EPS),np.log(later.T+ch.EPS)]))
    train=(logs,*train[1:])
    shift=np.column_stack([v[track.SHIFT],v.role.eq("reserved"),v.role.eq("outside"),
                           (v.gut_date-v["last"]).dt.days/30,(v.r_gut_date-v.r_last).dt.days/30])
    base=np.column_stack([ch.confounders(v,np.ones(len(v),bool)),shift])
    diet=v[["fiber","r_fiber",*ch.EXTRA]].to_numpy(float)
    designs={k:iv.design(t,k) for k in ("scheduled","size")}
    return (ids,codes,survey,train,fold,serum,keep,gd,gt,base,diet,designs)


def changes(base,diet,scores):
    before,after=np.split(scores,2)
    delta=diet[:,1]-diet[:,0]
    extra=np.column_stack([base,clipped(diet[:,2:])])
    most=np.column_stack([extra,diet[:,0],before])
    return {k:track.link(ctrl,delta,after-before)[0] for k,ctrl in
            (("change",base),("other_foods",extra),("initial",most))}


def one(prep,rep):
    ids,codes,survey,train,fold,serum,keep,gd,gt,base,diet,designs=prep
    rng=np.random.default_rng(np.random.SeedSequence([SEED,rep])) if rep else None
    iq,im=[r[i] for r,i in zip(ids,h.indices(codes,rng),strict=True)]
    rv,=h.indices([gd],rng)
    rt,=h.indices([gt],rng)
    x=h.survey_fit(*survey,iq)
    oof,u=h.j.project(train,fold,im,len(keep)+2*len(gd))
    y,constant=h.serum_fit(*serum,im,train[-1][:,0],oof)
    data=np.column_stack([x,u[:len(keep)],y])[keep][rt]
    st=u[len(keep):].reshape(2,-1)[:,rv].ravel()
    out=changes(base[rv],diet[rv],st)
    for key,c in designs.items():
        row=b.effects(c[rt],data)
        for k in ("a","b","follow","prior","change","conditioned","outcome_adjusted"):
            out[key+"."+k]=row[k]
    return out,constant


def run(prep,draws=DRAWS):
    point,_=one(prep,0)
    cube=np.empty((draws,len(point)))
    start=time.monotonic()
    count=0
    for j in range(draws):
        row,n=one(prep,j+1)
        cube[j]=list(row.values())
        count+=int(n>0)
        if draws>=250 and (j in (0,9,draws-1) or (j+1)%100==0):
            print("DRAW",j+1,round(time.monotonic()-start,2))
    stats=b.summary(point,cube)
    both={}
    for term in ("follow","conditioned","outcome_adjusted","change"):
        for spec in ("scheduled","size"):
            k=spec+"."+term
            i,l=[list(point).index(name) for name in ("other_foods",k)]
            both[k]=int(((cube[:,i]>0)&(cube[:,l]>0)).sum())
    return stats,both,count


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=ch.OUT/"estimates.json"
    other=h.OUT/"estimates.json"
    old=s.get(parent)
    check(old["code"]==sha(Path(ch.__file__)) and s.get(other)["code"]==sha(Path(h.__file__)),
          "family and resampling references")
    prep=prepare()
    ids,codes,survey,train,fold,serum,keep,gd,gt=prep[:9]
    check(len(gd)==old["n"] and len(gt)==old["evaluation"] and gd.max()+1==old["nf"],"groups")
    counts=dict(question=len(ids[0]),gut=len(ids[1]),lipids=int(serum[2][ids[1]].sum()),
                diaries=len(gd),serum=len(gt),families=int(np.concatenate(codes).max()+1))
    print("PANELS",counts)
    rows,both,flat=run(prep)
    for k,r in rows.items():
        print(k,round(r["value"],6),np.round(r["limits"],6),r["positive"])
    print("POSITIVE PAIRS",both)
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),refit=sha(other),counts=counts,
                    rows=rows,positive=both,flat=flat,seed=SEED,draws=DRAWS))
    print("SERUM SHARED SCORE VERIFIED",sha(dest))


if __name__=="__main__":
    main()
