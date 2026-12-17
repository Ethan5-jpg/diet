"""Conditional-on-selection bootstrap for the nominated assay annotation.

Relearn diet and microbial directions on synchronized separate training
families and resample the full 133-person time-ordered study, retaining
the original four missing pairs as missing. Diet x three is the selected
product. Evaluate both the three-taxon score as the intermediate and
the learned gut intermediate with its slopes modified by the three taxa.
The bootstrap does not undo assay selection in phenotype_scan.
"""
import study_io as io
import panels as pa
import lysope_detail as ld
import decompose as de
import serum_refit as h
import resampling as rr
import numpy as np
import pandas as pd
from scores import EPS,confounders
from paths import orthogonal
from inventory import FAM,check

DRAWS=1999
SEED=971243


def one_design(c,raw,y):
    # X, learned score M, diversity, three-taxon score Z centered on complete cases.
    x,m,div,z=raw.T
    q=orthogonal(c)
    mat=np.column_stack([x,z,x*z,y])
    a=mat-q@(q.T@mat)
    first=a[:,0]@a[:,1]/(a[:,0]@a[:,0])
    direct,b,d=de.coefficients(a[:,:3],a[:,3])
    parts=de.partition(first,direct,b,d)
    joint=de.calc(c,raw,y[:,None])[0]
    check(np.isclose(joint["three_product"],d),"same modifier")
    for key in ("a0","b0","az","bz","low","high","gap"):
        parts["via_score_"+key]=joint["three_"+key]
    for label,val in zip(("q25","q75"),np.quantile(z,[.25,.75]),strict=True):
        parts[label]=direct+d*val
    return parts


def calculate(c,raw,y):
    x,_,_,z=raw.T
    rows={}
    for name,u,v in (("prior",c,y[:,0]),("follow",c,y[:,1]),("change",c,y[:,1]-y[:,0]),
                     ("conditioned",np.c_[c,y[:,0]],y[:,1])):
        for key,value in one_design(u,raw,v).items():
            rows[name+"."+key]=value
    val=pa.iv.randomized(c,x,y[:,0],z,y[:,1],True)
    rows.update(integrated_low=val["indirect_low"],integrated_high=val["indirect_high"],
                integrated_gap=val["indirect_high"]-val["indirect_low"])
    for k in ("product","mediated_int","via_score_gap"):
        check(np.isclose(rows["follow."+k]-rows["prior."+k],rows["change."+k]),"time contrast")
    return rows


def prepare():
    panel,t,parts,ab,complete,pair=ld.data()
    d,q,tr,_,_,family,taxa,_,_,fit=parts
    v=d.loc[fit]
    survey=(h.e.predictors(q.loc[tr]).to_numpy(float),d.loc[tr,"fiber"].to_numpy(float),
            h.e.predictors(t).to_numpy(float))
    other,names=io.s.abundance(d)
    check(taxa==names,"feature order")
    pool=family.loc[d.index[tr|fit]].unique()
    groups=[pd.Index(pool).get_indexer(family.loc[d.index[k]]) for k in (tr,fit)]
    check(not set(pool)&set(t[FAM]),"training overlap")
    logs=np.ascontiguousarray(np.log(np.vstack([other[fit],ab])+EPS).T)
    support=np.ascontiguousarray((other[fit]>0).T,dtype=np.float32)
    train=(logs,support,confounders(v,np.ones(len(v),bool)),v[["fiber"]].to_numpy(float))
    def run(rng):
        iq,im=h.indices(groups,rng)
        it,=h.indices([panel.groups],rng)
        x=h.survey_fit(*survey,iq)
        m=rr.ridge(*train,im,len(v)+np.arange(len(t)))[0][:,0]
        if rng is None:
            check(np.allclose(x,panel.raw[:,0]) and np.allclose(m,panel.raw[:,1]),"relearn")
        doses=io.dosage(np.c_[x,m,panel.raw[:,2:]][it])
        obs=doses[complete[it]]
        obs-=obs.mean(0)
        test=it[complete[it]]
        y=pa.sf.scaled(pair[test])
        out={}
        for model in ("basic","full"):
            row=calculate(panel.controls[model][test],obs,y)
            out.update({model+"."+k:v for k,v in row.items()})
        return out
    return run


def main():
    io.preflight()
    source=io.result("lysope_detail")["rows"]
    evaluate=prepare()
    point=evaluate(None)
    for m,label in (("basic","basic"),("full","combined")):
        for stage in ("prior","follow","change","conditioned"):
            check(np.isclose(point[m+"."+stage+".product"],source[label][stage]["beta"]),"product")
    focus=[k for k in point if ".prior." not in k and
           k.split(".")[-1] in ("product","mediated_int","via_score_gap","integrated_gap")]
    rep=[]
    for i in range(1,DRAWS+1):
        row=evaluate(np.random.default_rng(np.random.SeedSequence([SEED,i])))
        check(list(row)==list(point),"column order")
        rep.append(row)
        if i==1 or i%200==0 or i==DRAWS:
            print("DRAW",i,flush=True)
    summary=de.summary(point,rep,focus)
    for k in focus:
        r=summary["rows"][k]
        print(k,*(round(v,6) for v in (r["value"],*r["ci"],*r["sim"])))
    io.save(__file__,dict(seed=SEED,**summary),["panels.py","interaction_stats.py","lysope_detail.py",
                                                  "decompose.py","dxa_timing.py"],["lysope_detail"])


if __name__=="__main__":
    main()
