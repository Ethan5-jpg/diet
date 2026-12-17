"""PE interaction ranks under complete household deletions and wild tests.

Use one ranking pool: eligible single taxa and the triad. Include an extra
diagnostic replacing each component of the triad in turn. Fix measurement
scales for the deletion analysis, but refit the full regression and the
family-cluster variance. Never present the deletion frequencies as a CI.
"""
import pe_core as p
import pe_stats as st
import pe_wild as wild
import pe_specificity as sp
import numpy as np
from inventory import check


def batch(c,x,d,z,y,g):
    # Share the nuisance projection [C, X, D, X:D] across all columns of Z.
    # Separate 4-column regressions recover exactly the target and CR1 SE.
    q=p.orthogonal(np.c_[c,x,d,x*d])
    n,m=z.shape
    a=z[:,:,None]*np.c_[np.ones(n),d,x,d*x][:,None,:]
    w=a.reshape(n,-1)
    a=(w-q@(q.T@w)).reshape(n,m,4).transpose(1,0,2)
    b=y-q@(q.T@y)
    gram=a.transpose(0,2,1)@a
    inv=np.linalg.inv(gram)
    beta=(inv@(a.transpose(0,2,1)@b)[:,:,None])[:,:,0]
    e=b[None,:]-(a@beta[:,:,None])[:,:,0]
    score=(a@inv[:,:,-1:])[:,:,0]*e
    groups=p.groups(g)
    nf=groups.max()+1
    cluster=np.zeros((nf,m))
    np.add.at(cluster,groups,score.T)
    k=q.shape[1]+4
    se=np.linalg.norm(cluster,axis=0)*np.sqrt(nf/(nf-1.)*(n-1.)/(n-k))
    check(np.min(se)>1.e-12 and np.isfinite(se).all(),"family errors")
    return np.c_[beta[:,-1],beta[:,-1]/se]


def rank(z,i,n):
    return 1+int(np.sum(np.abs(z[:n,1])>abs(z[i,1])+1.e-9))


def data(r):
    form=np.log1p(sp.ck.codes(r.t)[sp.ck.COOK])
    ok=np.isfinite(form)
    x=p.io.dosage(form[ok])
    d=r.d[ok]
    a=r.ab[r.sel][ok]
    ids=p.panel_indices(r.parts[6])
    eligible,_,parts,_=sp.alternatives(a,d,ids)
    labels=[str(r.parts[6][j]).rsplit("|",1)[-1] for j in eligible]+["triad"]
    names={name:int(np.flatnonzero(eligible==j)[0]) for j,name in zip(ids,p.LABELS,strict=True)}
    names["triad"]=len(eligible)
    panels=[a[:,eligible],a[:,ids].sum(1,keepdims=True)]
    for group in parts:
        panels.append(np.column_stack([a[:,s].sum(1) for s in group]))
    z=p.io.dosage(np.log1p(np.column_stack(panels)/.0001))
    y=sp.lip.panels(r)
    target={k:p.scaled(y[k][ok]) for k in ("PE","pe_36:3")}
    return r.c[ok],x,d,z,target,p.groups(r.g[ok]),names,labels


def deletions(c,x,d,z,y,g,names,n):
    base=batch(c,x,d,z,y,g)
    samples=[]
    for j in np.unique(g):
        i=g!=j
        samples.append(batch(c[i],x[i],d[i],z[i],y[i],g[i]))
    draws=np.stack(samples)
    r={}
    for name,i in names.items():
        h=np.array([rank(w,i,n) for w in draws])
        r[name]=dict(rank=rank(base,i,n),range=[int(h.min()),float(np.median(h)),int(h.max())],
                     beta=[float(draws[:,i,0].min()),float(draws[:,i,0].max())],
                     first=int((h==1).sum()),top5=int((h<=5).sum()))
    for j,k in enumerate(p.LABELS):
        part=np.abs(draws[:,n+j*sp.NEAR:n+(j+1)*sp.NEAR,1])
        v=np.abs(draws[:,names["triad"],1])
        r[k]["all_weaker"]=int(np.sum(part.max(1)<v))
        r[k]["median_weaker"]=int(np.sum(np.median(part,1)<v))
    return r,base


def main():
    p.prepare()
    prior=p.result("pe_specificity")["rows"]
    p.result("pe_wild")
    c,x,d,z,target,g,names,labels=data(p.cohort())
    n=len(labels)
    nf=int(g.max()+1)
    weights=2*np.random.default_rng(wild.SEED).integers(0,2,size=(wild.DRAWS,nf),dtype=np.int8)-1
    maximum=np.zeros(wild.DRAWS)
    records=[]
    scores=[]
    detail={}
    print("SCOPE",n,nf,wild.DRAWS,flush=True)
    for key,pair in target.items():
        for phase in ("change","conditioned"):
            h=p.precov(c,d,pair,phase)
            y=p.series(pair)[phase]
            tag=key+"."+phase
            desc,base=deletions(h,x,d,z,y,g,names,n)
            detail[tag]=desc
            for name,j in names.items():
                check(np.isclose(base[j,0],prior[tag]["estimates"][name]["beta"]),"prior fit")
            for j in range(n):
                row,draws=wild.run(h,x,d,z[:,j],y,g,weights)
                check(np.allclose(base[j],[row["beta"],row["t"]]),"CR1 and batch match")
                maximum=np.maximum(maximum,draws)
                row.update(key=tag,label=labels[j],position=j)
                records.append(row)
                scores.append(st.single(h,x,d,z[:,j],y,g)[2])
            print("STEP",tag,len(records),flush=True)
    st.signs(records,scores)
    adj=p.adjusted([r["wild"] for r in records])
    for a,h in zip(records,adj,strict=True):
        a["holm_wild"]=float(h)
        a["maximum"]=float((1+np.sum(maximum>=abs(a["t"])-1.e-10))/(wild.DRAWS+1))
    print("FAMILY",len(records),*[sum(r[k]<.05 for r in records) for k in ("holm","maxp","holm_wild","maximum")])
    for key,rows in detail.items():
        current=[a for a in records if a["key"]==key]
        top=max(current[:-1],key=lambda a:abs(a["t"]))
        print("BEST",key,top["label"],p.nums(top["beta"],top["t"],top["p"],top["wild"],top["maximum"]))
        for k,j in names.items():
            h=current[j]
            r=rows[k]
            check(np.isclose(h["maxp"],prior[key]["estimates"][k]["maxp"]),"same aligned scores")
            print("RANK",key,k,r["rank"],*r["range"],r["first"],r["top5"],
                r.get("all_weaker","-"),r.get("median_weaker","-"),
                p.nums(*r["beta"],h["t"],h["wild"],h["maximum"],h["holm_wild"]))
    for h in records:
        if min(h[k] for k in ("holm","maxp","holm_wild","maximum"))<.05:
            print("HIT",h["key"],h["label"],p.nums(h["beta"],h["holm"],h["maxp"],h["holm_wild"],h["maximum"]))
    p.write(__file__,dict(ranks=detail,results=records,nf=nf,n=n,seed=wild.SEED,draws=wild.DRAWS),
        ["pe_specificity","pe_wild"])


if __name__=="__main__":
    main()
