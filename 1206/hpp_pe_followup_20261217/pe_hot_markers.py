"""Identify candidate taxa and molecules for the tagged cooked-item signal.

Compare follow-up item weights with earlier reported cooked portions.
Test all single markers and the parallel individual-marker model on the
same rows for each endpoint. Align family scores across overlapping tests.
"""
import pe_core as p
import pe_stats as st
import pe_preparation as prep
import pe_lipids as lip
import pe_cooked as ck
import numpy as np
import pandas as pd
from inventory import check


def endpoints(r):
    raw=lip.panels(r)
    return {k:q for k,q in raw.items() if k.startswith("pe_") or k in ("PE","others","relative")}


def estimate(r,exposures,traits):
    raw=r.raw[r.sel]
    ab=np.log1p(np.c_[raw,raw.sum(1)]/.0001)
    out={}
    tests=[]
    scores=[]
    pairs=[]
    for key,val in exposures.items():
        for label,target in traits.items():
            ok=np.isfinite(val)&np.isfinite(target).all(1)
            x=p.io.dosage(val[ok])
            g,fam=pd.factorize(r.g[ok])
            d=r.d[ok]
            m=p.io.dosage(ab[ok])
            y=p.scaled(target[ok])
            for clock in ("change","conditioned"):
                c=p.precov(r.c[ok],d,y,clock)
                outcome=p.series(y)[clock]
                row={}
                for j,name in enumerate((*p.LABELS,"triad")):
                    a,u,s=st.single(c,x,d,m[:,j],outcome,g)
                    b=a["gap"]
                    b.update(n=len(g))
                    tests.append(b)
                    aligned=np.zeros(r.nf)
                    aligned[fam]=s
                    scores.append(aligned)
                    row[name]=b
                q,_,_=st.moderation(c,x,d,m[:,:3],outcome,g,p.LABELS)
                pairs.extend(q[n]["gap"] for n in p.LABELS)
                row["joint"]=q
                out[".".join((key,label,clock))]=row
    st.signs(tests,scores)
    p.st.correct(pairs,"holm")
    return out


def main():
    p.prepare()
    p.result("pe_lipids")
    a=p.result("pe_hot")
    r=p.cohort()
    frames=prep.attach(r)[0]
    food=frames["full"]
    q=np.log1p(ck.codes(r.t)[ck.COOK])
    w=food.hot_weight.to_numpy(float)
    source={"form":q,"item":w,"union":frames["union"].hot_weight.to_numpy(float),"item_fiber":food.hot_fiber.to_numpy(float)}
    targets=endpoints(r)
    rows=estimate(r,source,targets)
    check(np.isclose(rows["item.PE.change"]["triad"]["beta"],
            a["checks"]["main.change"]["ordinary"]["beta"]),"replay")
    print("TESTS",4*len(rows),3*len(rows))
    for k,v in rows.items():
        b=v["triad"]
        print("MARK",k,b["n"],*[p.nums(v[i]["beta"],v[i]["p"],v[i]["maxp"],v[i]["holm"])
                      for i in ("triad",*p.LABELS)])
        t=v["joint"]
        print("TOGETHER",k,t["joint"],t["equality"],
              *[p.nums(t[i]["gap"]["beta"],t[i]["gap"]["p"],t[i]["gap"]["holm"]) for i in p.LABELS])
    p.write(__file__,dict(rows=rows,draws=st.DRAWS,seed=st.SEED),["pe_lipids","pe_hot"])


if __name__=="__main__":
    main()
