"""Parallel dietary mediation scores for matched oral and gut microbiomes.

Train both microbial scores on identical external families. To avoid favoring
the gut by construction, also learn serum directions with oral scores and with
an equally weighted combination of both training signals. All samples in the
evaluation set occur after diet history and before the later blood draw.
    python -B profiles/serum_sites.py
"""
import os
from pathlib import Path
import sweep as s
import serum_forward as m
import serum_sensitivity as a
import fiber_sites as sites
import numpy as np
import pandas as pd
from inventory import PID, FAM, D, W20, WORK, PROJECT, KEY, check, write, read, samples, shared, sha
from features import load
from scores import train_score, apply_score, confounders
from paths import clipped, zscore, adjusted
from scipy.special import entr
from scipy.stats import t as student

OUT=WORK/"serum_sites"
LABELS=("gut","oral","gut_diversity","oral_diversity","gap")
SCORES=("original","balanced","gut_directed","oral_directed")
MODELS=("basic","combined","conditional")


def intake(t):
    r=samples(t[KEY].reset_index(drop=True))
    keys=KEY+["sample_id"]
    z=r.loc[r.site.eq("oral"),keys+["mdate"]]
    v=t.copy()
    v["oral_date"]=z.set_index(PID).mdate.reindex(t.index)
    use=((v.oral_date-v.question).dt.days.between(1,m.co.PRE_DAYS)&v.oral_date.gt(v.y0)
         &(v.y1-v.oral_date).dt.days.between(*m.co.LAGS))
    return v.loc[use],z


def mouth(v,reg):
    p=shared("oral_selected_abundance")
    ref=PROJECT/f"data_qc/{W20}/access_receipts/004.json"
    check(sha(p)==s.get(ref)["source_sha256"],"oral receipt")
    taxa=s.get(D/"oral_taxa.json")
    keys=KEY+["sample_id"]
    tab=read(p,keys+["site"]+taxa,v)
    z=reg.merge(tab,on=keys,validate="one_to_one").set_index(PID).reindex(v.index)
    check(z.site.eq("oral").all() and z.mdate.eq(v.oral_date).all(),"oral dates")
    ab=z[taxa].to_numpy(float)
    ok=np.isfinite(ab).all(axis=1)
    a=ab[ok]
    check((a>=0).all() and np.allclose(a.sum(axis=1),1,atol=.001,rtol=0),"oral data")
    return v.loc[ok].copy(),a/a.sum(axis=1,keepdims=True),taxa


def aligned(d,fit,oral_fields):
    use=fit&sites.valid(d)
    u=d.loc[use]
    a,_=s.abundance(d)
    with load("oral.npz") as source:
        ix=pd.Index(source["pid"]).get_indexer(u.index)
        check((ix>=0).all() and source["taxa"].tolist()==oral_fields,"training taxa")
        oral=source["ab"][ix]
    check(np.isfinite(oral).all() and u[FAM].nunique()>=200,"site sample")
    y=s.training_panel(d.loc[d.role.eq("discovery")]).loc[u.index]
    return u,y,a[use],oral


def balanced(g,o):
    return zscore(clipped(np.column_stack([g,o]))).mean(axis=1)


def prepare():
    t,_,_,parts=m.locked()
    d,_,_,_,_,family,taxa,_,_,fit=parts
    v,oral,names=mouth(*intake(t.loc[m.selected(t)]))
    gut,ix=m.stool(v,taxa)
    check(ix.equals(v.index),"gut matches")
    u,y,g,o=aligned(d,fit,names)
    check(not set(family.loc[u.index])&set(v[FAM]),"overlapping families")
    c=confounders(u,np.ones(len(u),bool))
    values=[]
    for label,tr,obs in [("gut",g,gut),("oral",o,oral)]:
        spec=train_score(tr,u.fiber.to_numpy(float),c)
        v[label]=apply_score(obs,spec)
        v[label+"_diversity"]=entr(obs).sum(axis=1)
        values.append(m.a.training_score(u,tr))
    directions=[balanced(*values),*values]
    meta=dict(training=len(u),families=int(u[FAM].nunique()),assays={})
    v["original0"],v["original1"]=v.serum0,v.serum1
    for name,z in zip(SCORES[1:],directions,strict=True):
        rule=m.a.profiles(u,y,z)
        recipe=rule[("lipid","fiber")]
        waves=m.paired(v,recipe[0])
        meta["assays"][name]=dict(n=recipe[-1],digest=s.fingerprint(rule))
        for j,w in enumerate(waves):
            v[name+str(j)]=s.score_profile(w,recipe)[0]
    w=a.enrich(v)
    columns=a.SIZE+[name+k for name in SCORES for k in ("0","1")]
    return w.dropna(subset=columns),meta


def effects(t):
    g,fam=pd.factorize(t[FAM])
    check(len(fam)>=m.MIN,"paired sites")
    x=zscore(clipped(t.x_predicted.to_numpy(float)))
    z=zscore(clipped(t[list(LABELS[:-1])].to_numpy(float)))
    d=a.designs(t)
    days=(t.oral_date-t.gut_date).dt.days.to_numpy(float)/30.
    rows={}
    for tag in SCORES:
        y=m.scaled(t[[tag+"0",tag+"1"]].to_numpy(float))
        for mod in MODELS:
            c=np.column_stack([d["combined" if mod=="combined" else "basic"],days])
            if mod=="conditional":
                c=np.column_stack([c,y[:,0]])
            alpha,beta,ab,test,infl,direct,total=sites.parallel(c,x,z,y[:,1:],g)
            terms={}
            for j,k in enumerate(LABELS[:-1]):
                terms[k]=dict(a=float(alpha[j]),b=float(beta[j,0]),value=float(ab[j,0]),
                              se=float(np.linalg.norm(infl[j,:,0])),p=float(test[j,0]))
            gap=ab[0,0]-ab[1,0]
            error=np.linalg.norm(infl[0,:,0]-infl[1,:,0])
            p=2*student.sf(abs(gap)/max(1.e-12,error),len(fam)-1)
            terms["gap"]=dict(value=float(gap),se=float(error),p=float(p))
            rows[tag+"."+mod]=dict(terms=terms,direct=float(direct[0]),total=float(total[0]))
    records=[w for r in rows.values() for w in r["terms"].values()]
    for w,p in zip(records,adjusted([v["p"] for v in records]),strict=True):
        w["holm"]=float(p)
    return rows


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=m.OUT/"estimates.json"
    t,meta=prepare()
    stats=effects(t)
    print("SITES",meta["training"],meta["assays"]["balanced"]["n"],len(t),t[FAM].nunique())
    for k,r in stats.items():
        w=r["terms"]
        print(k,*(round(w[z]["value"],6) for z in LABELS),
              *(round(w[z][v],6) for z in ("gut","oral","gap") for v in ("p","holm")))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),sites=sha(Path(sites.__file__)),
                    sensitivity=sha(Path(a.__file__)),meta=meta,n=len(t),nf=int(t[FAM].nunique()),stats=stats))
    print("SERUM SITES VERIFIED",sha(dest))


if __name__=="__main__":
    main()
