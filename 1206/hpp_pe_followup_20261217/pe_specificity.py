"""How unusual are the early PE interactions among measured stool markers?

Benchmark all well-detected species and the three nominated candidates with
the same people, predictors and outcomes. Form alternative triads by matching
each taxon on detection and the mean and SD of nonnegative log abundance.
Use no PE value to choose the comparison markers. Panel ranks are descriptive,
not randomization P values. No taxon outside the original panel is nominated.
"""
import pe_core as p
import pe_lipids as lip
import pe_cooked as ck
import pe_stats as st
from itertools import product
import numpy as np
from inventory import check

NEAR=12


def alternatives(a,d,target,near=NEAR):
    eligible=np.flatnonzero(np.logical_and.reduce([((a[d==j]>0).sum(0)>=10) for j in (0,1)]))
    check(set(target)<=set(eligible),"eligible panel")
    raw=np.log1p(a/.0001)
    profile=np.c_[(a>0).mean(0),raw.mean(0),raw.std(0)]
    sd=profile[eligible].std(0)
    check(sd.min()>0,"matching features")
    pool=np.setdiff1d(eligible,target)
    check(len(pool)>=near,"alternatives available")
    def closest(j):
        dist=np.sum(((profile[pool]-profile[j])/sd)**2,axis=1)
        return pool[np.argsort(dist,kind="stable")[:near]]
    choices=[closest(j) for j in target]
    # Collapse duplicate unordered panels when matched neighborhoods overlap.
    triads=sorted({tuple(sorted(w)) for w in product(*choices) if len(set(w))==3})
    check(len(triads)>=10,"distinct alternatives")
    parts=[]
    for j,other in enumerate(choices):
        models=[]
        for k in other:
            v=list(target)
            v[j]=int(k)
            models.append(tuple(v))
        parts.append(models)
    info=[dict(target=profile[j].tolist(),matched=profile[v].mean(0).tolist())
          for j,v in zip(target,choices,strict=True)]
    return eligible,triads,parts,info


def benchmark(c,x,d,y,g,a,target,eligible,triads,parts):
    def test(v):
        z=p.io.dosage(np.log1p(v/.0001))
        return st.single(c,x,d,z,y,g)
    def stats(v):
        return np.array([v["beta"],v["beta"]/v["se"]])
    def panel(indices):
        return stats(test(a[:,indices].sum(1))[0]["gap"])
    all_rows=[]
    all_scores=[]
    main={}
    for j in eligible:
        r,_,s=test(a[:,j])
        row=r["gap"]
        all_rows.append(row)
        all_scores.append(s)
        if j in target:
            main[p.LABELS[target.index(j)]]=row
    standard=p.io.dosage(np.log1p(a[:,target].sum(1)/.0001))
    v,_,s=st.single(c,x,d,standard,y,g)
    main["triad"]=v["gap"]
    ranks={}
    z=np.stack([stats(h) for h in all_rows])
    for k,r in main.items():
        w=stats(r)
        ranks[k]=dict(beta=int((abs(z[:,0])>abs(w[0])+1.e-10).sum()+1),
                      t=int((abs(z[:,1])>abs(w[1])+1.e-10).sum()+1))
    def compare(items):
        mat=np.stack([panel(i) for i in items])
        w=stats(main["triad"])
        return dict(n=len(items),beta=np.quantile(mat[:,0],[.025,.5,.975]).tolist(),
                    extreme=int(np.sum(abs(mat[:,0])>=abs(w[0]))),
                    extreme_t=int(np.sum(abs(mat[:,1])>=abs(w[1]))))
    alt=dict(all=compare(triads))
    for label,group in zip(p.LABELS,parts,strict=True):
        alt[label]=compare(group)
    return dict(estimates=main,rank=ranks,replace=alt),all_rows+[main["triad"]],all_scores+[s]


def main():
    p.prepare()
    prior=p.result("pe_hot_markers")["rows"]
    p.result("pe_taxa")
    r=p.cohort()
    form=np.log1p(ck.codes(r.t)[ck.COOK])
    keep=np.isfinite(form)
    x=p.io.dosage(form[keep])
    d=r.d[keep]
    g=p.groups(r.g[keep])
    a=r.ab[r.sel][keep]
    panels=lip.panels(r)
    ids=p.panel_indices(r.parts[6])
    check(len(form[keep])==124 and np.allclose(a[:,ids],r.raw[r.sel][keep]),"cooked sample")
    eligible,triads,parts,info=alternatives(a,d,ids)
    print("SCOPE",len(g),len(eligible),len(triads),flush=True)
    for name,h in zip(p.LABELS,info,strict=True):
        print("MATCH",name,p.nums(*h["target"],*h["matched"]),flush=True)
    rows={}
    tests=[]
    scores=[]
    for label in ("PE","pe_36:3"):
        pair=p.scaled(panels[label][keep])
        for phase in ("change","conditioned"):
            y=p.series(pair)[phase]
            c=p.precov(r.c[keep],d,pair,phase)
            v,u,h=benchmark(c,x,d,y,g,a,ids,eligible,triads,parts)
            key=label+"."+phase
            for name,result in v["estimates"].items():
                check(np.isclose(result["beta"],prior["form."+key][name]["beta"]),"matching target")
            rows[key]=v
            tests.extend(u)
            scores.extend(h)
            print("STEP",key,len(tests),flush=True)
    st.signs(tests,scores)
    print("FAMILY",len(tests),*[sum(r[k]<.05 for r in tests) for k in ("holm","maxp")])
    for label,row in rows.items():
        for name,h in row["estimates"].items():
            ranks=row["rank"][name]
            print("RANK",label,name,ranks["beta"],ranks["t"],
                  p.nums(h["beta"],h["p"],h["holm"],h["maxp"]))
        for kind,a in row["replace"].items():
            print("PANEL",label,kind,a["n"],a["extreme"],a["extreme_t"],p.nums(*a["beta"]))
    p.write(__file__,dict(rows=rows,matched=info,species=len(eligible),near=NEAR,
            tests=len(tests),draws=st.DRAWS,seed=st.SEED),["pe_hot_markers","pe_taxa"])


if __name__=="__main__":
    main()
