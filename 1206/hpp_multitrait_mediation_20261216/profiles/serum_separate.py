"""Train all three score regressions in mutually exclusive family thirds.

Freeze the feature dictionaries, eligibility and penalty rules. For each
partition, rotate the thirds through all six permutations. A single fit
uses one group to calibrate the questionnaire, the next to train the stool
score and the last to regress held-out stool scores on earlier serum panels.
No paired evaluation family is in the training pool. The benchmark is the
first allocation, selected by seed alone. Ranges over the allocations are
sensitivity diagnostics on the same evaluation sample. The ensemble reuses
families across allocations and must be distinguished from a single fit.
Intervals here resample evaluation families only.
    python -B profiles/serum_separate.py
"""
import os
from itertools import permutations
from pathlib import Path
import sweep as s
import resampling as r
import serum_refit as h
import serum_intervals as b
import serum_order_refit as old
import numpy as np
from inventory import WORK, check, sha, write

OUT=WORK/"serum_separate"
SEED=970622
BLOCKS=20
DRAWS=4999
TARGETS=("prior","follow","conditioned","outcome_adjusted","change")
CODES=("survey","stool","serum0","serum1")


def splits(groups,blocks=BLOCKS):
    survey,train=groups
    check(min(survey.min(),train.min())>=0,"family index")
    n=max(survey.max(),train.max())+1
    rng=np.random.default_rng(SEED)
    for _ in range(blocks):
        role=rng.permutation(n)%3
        for a,b1,d in permutations(range(3)):
            ix=np.flatnonzero(role[survey]==a)
            im=np.flatnonzero(role[train]==b1)
            iy=np.flatnonzero(role[train]==d)
            sets=[set(survey[ix]),set(train[im]),set(train[iy])]
            check(sum(map(len,sets))==len(set.union(*sets)),"family overlap")
            yield ix,im,iy


def train_once(inputs,ids):
    groups,survey,train,fold,serum,g,c,ref=inputs
    ix,im,iy=ids
    n=int(serum[2][iy].sum())
    check(min(len(ix),len(im),n)>=150,"training size")
    x=h.survey_fit(*survey,ix)
    project=np.r_[iy,len(fold)+np.arange(len(g))]
    scores,size=r.ridge(*train,im,project)
    gut=scores[:,0]
    y,flat=h.serum_fit(*serum,iy,train[-1][:,0],gut[:len(iy)])
    val=np.column_stack([x,gut[len(iy):],y])
    return val,dict(nq=len(ix),ng=len(im),ny=n,ntaxa=size,flat=flat)


def agreement(data,ref):
    return {key:float(np.corrcoef(x,y)[0,1])
            for key,x,y in zip(CODES,data.T,ref.T,strict=True)}


def boot(c,v,g,draws=DRAWS):
    pt=b.effects(c,v)
    cube=np.empty((draws,len(pt)))
    sample=b.resampler(g)
    rng=np.random.default_rng(SEED+1)
    for j in range(draws):
        i=sample(rng)
        cube[j]=list(b.effects(c[i],v[i]).values())
    return b.summary(pt,cube)


def values(data,designs):
    out={}
    for model,c in designs.items():
        tab=b.effects(c,data)
        for term in TARGETS:
            out[model+"."+term]=tab[term]
    return out


def dispersion(rows):
    check(all(list(row)==list(rows[0]) for row in rows),"split fields")
    out={}
    for k in rows[0]:
        z=np.array([item[k] for item in rows],float)
        check(np.isfinite(z).all(),"split value")
        out[k]=dict(first=float(z[0]),range=np.quantile(z,[0,.1,.5,.9,1]).tolist(),
                    positive=int((z>0).sum()))
    return out


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=h.OUT/"estimates.json"
    other=old.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(h.__file__)) and
          s.get(other)["code"]==sha(Path(old.__file__)),"training methods")
    inputs,_,take,g,designs=old.prepare()
    ref=inputs[-1][take]
    designs={k:designs[k] for k in ("scheduled","size")}
    base=values(ref,designs)
    for k,v in base.items():
        key,term=k.split(".")
        if term in ("prior","follow","change","outcome_adjusted"):
            tag="stool_combined" if term=="outcome_adjusted" else term
            check(np.isclose(v,s.get(other)["stats"][key+".plant."+tag]["value"]),"benchmark")
    rows=[]
    allv=[]
    for ids in splits(inputs[0]):
        raw,info=train_once(inputs,ids)
        v=raw[take]
        rows.append(dict(**info,**agreement(v,ref),**values(v,designs)))
        allv.append(v)
    spread=dispersion(rows)
    print("STRICT",len(g),g.max()+1,"ROTATIONS",len(rows))
    for k,row in spread.items():
        print("SPLITS",k,round(row["first"],5),np.round(row["range"],5),row["positive"])
    out={}
    for run,data in (("first",allv[0]),("average",np.mean(allv,axis=0))):
        out[run]=dict(agreement=agreement(data,ref))
        print("AGREEMENT",run,np.round(list(out[run]["agreement"].values()),5))
        for key,c in designs.items():
            out[run][key]=stats=boot(c,data,g)
            for k in TARGETS:
                z=stats[k]
                print(run,key,k,round(z["value"],6),np.round(z["limits"],6))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),ordered=sha(other),
                    resampling=sha(Path(r.__file__)),n=len(g),nf=int(g.max()+1),
                    rows=rows,spread=spread,baseline=base,results=out,
                    blocks=BLOCKS,draws=DRAWS,seed=SEED))
    print("SERUM SEPARATE VERIFIED",sha(dest))


if __name__=="__main__":
    main()
