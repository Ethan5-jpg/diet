"""Check whether follow-up associations require fine-grained taxa.

Sum relative abundances within complete taxonomic prefixes before training
and compare a fitted genus, family and order score with the original. For
sensitivity remove leading baseline terms selected by training-only variation,
refit the score, and use simple equal-size microbial log contrasts. No feature
choice uses outcome data. No per-taxon attribution is implied by a ridge weight.
    python -B profiles/fiber_resolution.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_forward as f
import fiber_constraints as q
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from scores import EPS, confounders, train_score, apply_score, clr
from paths import adjusted, zscore, clipped, many, orthogonal

OUT=WORK/"fiber_resolution"
RANKS=(("genus","g"),("family","f"),("order","o"))
K=(1,5,20)
SETTINGS=("common","extended","stool_full","stool_past_dxa","stool_change","diary_past_dxa")


def prefix(name,rank):
    tokens=name.split("|")
    index=[j for j,k in enumerate(tokens) if k.startswith(rank+"__")]
    check(len(index)<=1,"ambiguous rank")
    if not index or not tokens[index[0]][3:]:
        return name
    return "|".join(tokens[:index[0]+1])


def collapse(ab,taxa,rank):
    check(ab.shape[1]==len(taxa),"source columns")
    groups,labels=pd.factorize(pd.Index([prefix(k,rank) for k in taxa]),sort=True)
    mat=np.zeros((len(ab),len(labels)),float)
    for j,col in enumerate(groups):
        mat[:,col]+=ab[:,j]
    check(np.allclose(mat.sum(1),ab.sum(1)),"mass conservation")
    return mat,list(labels)


def ranking(training,model):
    """Sort by the signed coefficient times training CLR standard deviation."""
    x=clr(training,model["sel"],model["eps"])
    size=x.std(0)*model["coef"]
    return model["sel"],size


def simplified(ab,selection,importance,k):
    idx=np.argsort(importance,kind="stable")
    low=selection[idx[:k]]
    high=selection[idx[-k:]]
    check(importance[idx[k-1]]<0 and importance[idx[-k]]>0,"signed sets")
    score=np.log(ab[:,high]+EPS).mean(1)-np.log(ab[:,low]+EPS).mean(1)
    return score


def recipes(d,ab,tr,ev,taxa):
    train=d.loc[tr]
    c=confounders(train,np.ones(len(train),bool))
    x=train.fiber.to_numpy(float)
    out,details={},{}
    def learn(name,w):
        model=train_score(w[tr],x,c)
        out[name]=apply_score(w[ev],model)
        details[name]=dict(input=w.shape[1],features=len(model["sel"]))
        return model
    fit=learn("original",ab)
    check(np.allclose(out["original"],d.loc[ev,"m_fwd"]),"replay")
    selection,weight=ranking(ab[tr],fit)
    for key,rank in RANKS:
        vals,_=collapse(ab,taxa,rank)
        learn(key,vals)
    for k in K:
        top=selection[np.argsort(-abs(weight),kind="stable")[:k]]
        z=np.delete(ab,top,axis=1)
        mass=z.sum(1,keepdims=True)
        check(np.all(mass>0),"empty remaining profile")
        learn("remove"+str(k),z/mass)
        out["contrast"+str(k)]=simplified(ab[ev],selection,weight,k)
    return out,details


def analyze(jobs,x,g,scores):
    table={}
    for label in SETTINGS:
        lookup,c,y,names=jobs[label]
        idx=np.flatnonzero(lookup>=0)
        j=lookup[idx]
        groups,units=pd.factorize(g[idx])
        v=orthogonal(c[j])
        r={}
        for name,score in scores.items():
            fiber,m=zscore(clipped(np.column_stack([x[idx],score[idx]]))).T
            test=many(v,fiber,m,y[j],groups)
            r[name]={k:dict(a=float(test["a"]),b=float(test["b"][i]),ab=float(test["ab"][i]),
                            se=float(test["sab"][i]),p=float(test["joint"][i])) for i,k in enumerate(names)}
        table[label]=dict(n=len(j),nf=len(units),tests=r)
    tests=[v for row in table.values() for vals in row["tests"].values() for v in vals.values()]
    for v,h in zip(tests,adjusted([t["p"] for t in tests]),strict=True):
        v["holm"]=float(h)
    return table,len(tests)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=q.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(q.__file__)),"comparison designs")
    d,cal,tr,ev,ab,_=f.input_data()
    _,taxa=s.abundance(d)
    scores,details=recipes(d,ab,tr,ev,taxa)
    jobs,x,g,spec=q.assessments(d,cal,tr,ev,ab)
    table,n=analyze(jobs,x,g,scores)
    print("SET",n,details)
    for label,row in table.items():
        for name,cells in row["tests"].items():
            print(label,name,row["n"]," ".join("%+.4f/%.3g"%(t["ab"],t["holm"]) for t in cells.values()))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),training=details,profiles=spec,planned=n,
                    correlations=np.corrcoef(np.stack(list(scores.values()))).tolist(),
                    methods=list(scores),panels=table))
    print("RESOLUTION VERIFIED",sha(dest))


if __name__=="__main__":
    main()
