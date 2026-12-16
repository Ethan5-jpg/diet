"""Exchange domain projections between two family-disjoint evaluation sets.

Use the discovery transform, then fit two weights in each panel. Test each
only in the opposite panel. For a given setting require both directions,
both methods and the original discovery fit to pass. This is an exploratory
test of reproducibility in reused data. The estimated outcomes differ by
direction so the sizes cannot be used as a paired phenotype ranking.
    python -B profiles/transport.py
"""
import os
from pathlib import Path
import itertools
import sweep as s
import pandas as pd
import numpy as np
from inventory import WORK, check, sha, write, FAM
from scores import confounders
from paths import adjusted, clipped, zscore, many, orthogonal

OUT=WORK/"transport"
METHODS=("discovery","slope","ridge")
SLOTS=tuple(itertools.product(s.SOURCES,s.X_NAMES,s.METHOD,s.MODEL))


def fit(view,x,m,c):
    """Marginal partial slopes and multivariate ridge, controlling for X."""
    mix=np.column_stack([c,x])
    q=orthogonal(mix)
    e=m-q@(q.T@m)
    check(e@e>1.e-9,"mediator variation")
    b=e@view/(e@e)
    w=s.ridge_direction(view,m,mix)
    return np.column_stack([b,w])


def test(z,other,discovery):
    d,x,m,c,g,_,_=z
    q=orthogonal(c)
    v=d@np.column_stack([discovery,other])
    keep=np.std(clipped(v),0)>1.e-10
    if not keep.all():
        return None
    y=zscore(clipped(v))
    if (np.linalg.norm(y-q@(q.T@y),axis=0)<1.e-8).any():
        return None
    r=many(q,x,m,y,g)
    check(np.allclose(r["direct"]+r["ab"],r["total"]),"path identity")
    return dict(n=len(d),families=int(g.max()+1),a=float(r["a"]),b=r["b"].tolist(),
                ab=r["ab"].tolist(),p=r["joint"].tolist())


def prepare(d,view,frac,mask,x,method,model,tag):
    use=mask & (frac>=s.MIN_FRACTION)
    if tag=="cgm":
        use &= d.device.notna().to_numpy()
    t=d.loc[use]
    g,fam=pd.factorize(t[FAM])
    if len(fam)<s.MIN_FAMILIES:
        return None
    c=np.column_stack([confounders(t,np.ones(len(t),bool),tag=="cgm"),frac[use]])
    if model=="extended":
        c=np.column_stack([c,s.extra(t,x)])
    if len(fam)<=c.shape[1]+3:
        return None
    diet,m=zscore(clipped(t[[x,x+"_"+method]].to_numpy(float))).T
    weights=fit(view[use],diet,m,c)
    return view[use],diet,m,c,g,weights,fam


def exchange(left,right,discovery):
    if left is None or right is None:
        return None
    check(not len(left[-1].intersection(right[-1])),"shared testing family")
    r=test(left,right[-2],discovery)
    o=test(right,left[-2],discovery)
    if r is None or o is None:
        return None
    # Every component must agree. No multiplication of dependent p values.
    positive=min(r["a"],o["a"],*r["b"],*o["b"])>0
    p=max(*r["p"],*o["p"]) if positive else 1.
    return dict(reserved=r,outside=o,p=p)


def screen(d,raw,weights,original=None,slots=SLOTS):
    check(d.index.equals(raw.index) and d.index.is_unique and d.role.isin(s.EVAL).all()
          and d.groupby(FAM).role.nunique().max()==1,"held-out family split")
    valid=s.common_rows(d)
    masks=[valid & d.role.eq(k).to_numpy() for k in s.EVAL]
    rows={}
    for tag,x,method,model in slots:
        key="/".join([tag,x,method,model])
        rows[key]=dict(p=1.,available=False)
        if (tag,x) not in weights or (model=="extended" and tag=="anth"):
            continue
        names,limits,b,_=weights[tag,x]
        view,frac=s.scale_apply(raw[list(names)].to_numpy(float),limits)
        panels=[prepare(d,view,frac,z,x,method,model,tag) for z in masks]
        pair=exchange(*panels,b)
        if pair is None:
            continue
        if original is not None:
            anchor=original.loc[(tag,x,method,model)]
            for role in s.EVAL:
                ref=pair[role]
                check(anchor["n_"+role[0]]==ref["n"] and
                      abs(anchor["ab_"+role[0]]-ref["ab"][0])<1.e-8,"discovery anchor")
        rows[key]=dict(**pair,available=True,features=len(names))
    check(len(rows)==len(slots),"test slots")
    for v,q in zip(rows.values(),adjusted([u["p"] for u in rows.values()]),strict=True):
        v["holm"]=float(q)
    return rows


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=s.SAVETO/"checks.json"
    info=s.get(parent)
    path=s.SAVETO/"domains.parquet"
    check(s.check_dirs()==info["code"] and sha(path)==info["domains"],"prior screen")
    base=pd.read_parquet(path).set_index(["source","x","method","model"],verify_integrity=True)
    data=s.joined()
    tr=data.loc[data.role.eq("discovery")]
    y=s.training_panel(tr)
    weights=s.learn(tr,y)
    check(s.fingerprint(weights)==info["recipe"],"discovery scores")
    d,n,k=s.evaluation_scores(data)
    names=sorted({key for fields,*_ in weights.values() for key in fields})
    results=screen(d,s.assemble(d,names),weights,base)
    print("EXCHANGE",len(results),"available",sum(r["available"] for r in results.values()),
          "pass",sum(r["holm"]<.05 for r in results.values()),"train",n,k)
    for label,r in sorted(results.items(),key=lambda v:v[1]["p"]):
        if not r["available"] or (r["holm"]>=.05 and not label.endswith("ordinary/basic")):
            continue
        print("%-40s %3d H%.4g"%(label,r["features"],r["holm"]),
              "  ".join("n%d "%r[g]["n"]+" ".join("%+.4f"%p for p in r[g]["ab"]) for g in s.EVAL))
    OUT.mkdir(mode=0o700)
    path=OUT/"estimates.json"
    write(path,dict(code=sha(Path(__file__)),parent=sha(parent),methods=METHODS,
                    tests=len(results),results=results))
    print("TRANSPORT VERIFIED",sha(path))


if __name__=="__main__":
    main()
