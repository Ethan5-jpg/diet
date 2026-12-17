"""Is the cooked-vegetable contrast specific to PE 36:3?

Compare the five annotated molecules on exactly the same people, units and
controls, using paired cluster influences. Adjustment for previous levels
includes all five and their interactions with history. Also compare 36:3
against the other paired species where only four are available.
"""
import pe_core as p
import pe_stats as st
import pe_lipids as lip
import pe_cooked as ck
import numpy as np
from inventory import check

FOCUS="pe_36:3"
COMPARATOR="pe_36:4"


def compute(c,d,x,z,pairs,g):
    # All contrasts are differences in follow-up SD units per dietary SD
    # and marker SD. The response contrast is not standardized again.
    n,k=pairs.shape[0],pairs.shape[2]
    check(n==len(d) and k>=2,"common rows")
    y=(pairs-pairs.mean(0))/pairs[:,1,:].std(0,ddof=1)
    weights=np.zeros((1 if k==2 else k+1,k))
    weights[0]=np.r_[1.,np.repeat(-1./(k-1),k-1)]
    keys=["vs_mean"]
    if k>2:
        weights[1:k,0]=1.
        weights[1:k,1:]=-np.eye(k-1)
        weights[k]=1./k
        keys.extend(["vs_"+str(j) for j in range(1,k)]+["mean"])
    out={}
    for label in ("change","conditioned"):
        a=c if label=="change" else np.c_[c,y[:,0],y[:,0]*d[:,None]]
        u=y[:,1]-y[:,0] if label=="change" else y[:,1]
        scalars=[st.single(a,x,d,z,v,g) for v in u.T]
        bet=np.array([h[0]["gap"]["beta"] for h in scalars])
        inf=np.stack([h[1] for h in scalars],axis=1)
        tests={}
        for name,w in zip(keys,weights,strict=True):
            m=p.st.interval(w@bet,inf@w)
            r=st.single(a,x,d,z,u@w,g)[0]["gap"]
            check(np.allclose([m["beta"],m["se"]],[r["beta"],r["se"]]),"paired contrast")
            tests[name]=m
        if k==5:
            w=weights[1:5]
            eq=p.st.wald(w@bet,inf@w.T)
        else:
            eq=None
        out[label]=dict(n=n,nf=int(g.max()+1),bet=bet.tolist(),tests=tests,equality=eq)
    return out


def compare(c,d,x,z,g,pairs):
    keep=np.isfinite(pairs).all(1)
    check(np.all(keep[:,0]|(keep.sum(1)>=4)),"lipid coverage")
    valid=np.isfinite(x)&keep[:,0]
    ans={}
    other=np.where(keep[:,None,1:],pairs[:,:,1:],np.nan)
    for key,ok in (("all5",valid&keep.all(1)),("available",valid&(keep.sum(1)>=4))):
        u=pairs[ok]
        if key=="available":
            avg=np.nanmean(other[ok],axis=2)
            u=np.stack([u[:,:,0],avg],axis=2)
        ans[key]=compute(c[ok],d[ok],p.io.dosage(x[ok]),p.io.dosage(z[ok]),u,p.groups(g[ok]))
    return ans


def main():
    p.prepare()
    p.result("pe_scope")
    p.result("pe_lipids")
    r=p.cohort()
    v=lip.panels(r)
    keys=[FOCUS,COMPARATOR]+[k for k in v if k.startswith("pe_") and k not in (FOCUS,COMPARATOR)]
    check(len(keys)==5,"annotated species")
    mat=np.stack([v[k] for k in keys],axis=2)
    print("ORDER",*keys,flush=True)
    results={}
    tests=[]
    eq=[]
    for name,x in (("cooked",np.log1p(ck.codes(r.t)[ck.COOK])),("fiber",r.t.x_predicted.to_numpy(float))):
        for label,z in (("triad",r.a.raw[r.sel,3]),("rectale",np.log1p(r.raw[r.sel,2]/.0001))):
            u=compare(r.c,r.d,x,z,r.g,mat)
            for block,table in u.items():
                for clock,row in table.items():
                    k=".".join((name,label,block,clock))
                    results[k]=row
                    tests.extend(w for tag,w in row["tests"].items() if tag!="mean")
                    if row["equality"] is not None:
                        eq.append(row["equality"])
    p.st.correct(tests,"holm")
    p.st.correct(eq,"holm")
    print("SCOPE",len(tests),len(eq))
    for k,row in results.items():
        h=row["equality"]
        print("SPECIES",k,row["n"],p.nums(*row["bet"]),p.nums(h["p"],h["holm"]) if h else "")
        for name,w in row["tests"].items():
            if name in ("vs_mean","vs_1","mean") or w["p"]<.05:
                print("DIFFERENCE",k,name,p.nums(w["beta"],*w["ci"],w["p"],w.get("holm",1.)))
    p.write(__file__,dict(order=keys,rows=results),["pe_scope","pe_lipids"])


if __name__=="__main__":
    main()
