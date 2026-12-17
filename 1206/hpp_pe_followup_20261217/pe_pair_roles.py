"""Check an R + E sum, E/R composition and a specific R by E interaction.

Follow-up of the high R+E prediction ranks, not a new validation cohort.
The four-way term asks whether the R by E departure from additivity in the
food slope differs with history. Include all lower terms and separately
allow curvature in each species. Distinguish this from a log of a sum.
"""
import pe_core as p
import pe_wild as wild
import pe_stats as st
import numpy as np
import pandas as pd
from inventory import check

SEED=512309


def definitions(raw,eps=.0001):
    v=np.log1p(raw/eps)
    r,b,e=p.io.dosage(v).T
    re=p.io.dosage(np.log1p((raw[:,0]+raw[:,2])/eps))
    bal=p.io.dosage(v[:,2]-v[:,0])
    return dict(sum=(re,None),givenB=(re,b),givenBoth=(re,np.c_[bal,b]),
                balance=(bal,np.c_[re,b]),B=(b,np.c_[re,bal]),
                product=(r*e,np.c_[r,b,e]),curved=(r*e,np.c_[r,b,e,r*r,e*e]))


def controls(c,x,d,nuisance):
    if nuisance is None:
        return c
    a=np.asarray(nuisance).reshape(len(d),-1)
    return np.c_[c,a,a*x[:,None],a*d[:,None],a*(d*x)[:,None]]


def analyze(c,x,d,raw,y,g,signs):
    records={}
    maxv=np.zeros(len(signs))
    point={}
    for k,a in (("T",raw.sum(1)),("E",raw[:,2]),("RE",raw[:,0]+raw[:,2])):
        z=p.io.dosage(np.log1p(a/.0001))
        u,inf,_=st.single(c,x,d,z,y,g)
        point[k]=(u["gap"],inf)
    differences={k:st.compare(*point["RE"],*point[k]) for k in ("T","E")}
    for name,(z,a) in definitions(raw).items():
        b=controls(c,x,d,a)
        row,t=wild.run(b,x,d,z,y,g,signs)
        maxv=np.maximum(maxv,t)
        records[name]=row
    check(np.isclose(records["sum"]["beta"],point["RE"][0]["beta"]),"sum effect")
    # Same central scale for estimates, varied offset for zero handling.
    offsets={}
    for v in (.00001,.001):
        values={}
        for name,(z,a) in definitions(raw,v).items():
            b=controls(c,x,d,a)
            values[name]=float(st.single(b,x,d,z,y,g)[0]["gap"]["beta"])
        offsets[str(v)]=values
    return records,differences,offsets,maxv


def main():
    p.prepare()
    p.result("pe_family_loss")
    p.result("pe_wild")
    r=p.cohort()
    table=wild.prep.attach(r)[0]["full"]
    exposures=dict(form=np.log1p(wild.ck.codes(r.t)[wild.ck.COOK]),
                   item=table.hot_weight.to_numpy(float),veg=table.all_fiber.to_numpy(float))
    targets=wild.lip.panels(r)
    signs=2*np.random.default_rng(SEED).integers(0,2,size=(wild.DRAWS,r.nf),dtype=np.int8)-1
    maxima=np.zeros(len(signs))
    records={}
    differences={}
    offsets={}
    for label,a in exposures.items():
        for name in ("PE","pe_36:3"):
            pair=targets[name]
            keep=np.isfinite(a)&np.isfinite(pair).all(1)
            gg,idx=pd.factorize(r.g[keep])
            x,d=p.io.dosage(a[keep]),r.d[keep]
            y=p.scaled(pair[keep])
            for clock in ("change","conditioned"):
                c=p.precov(r.c[keep],d,y,clock)
                key=".".join((label,name,clock))
                q,u,w,v=analyze(c,x,d,r.raw[r.sel][keep],p.series(y)[clock],gg,signs[:,idx])
                records.update({key+"."+k:dict(z,n=len(x)) for k,z in q.items()})
                differences.update({key+"."+k:z for k,z in u.items()})
                offsets[key]=w
                maxima=np.maximum(maxima,v)
        print("FINISH",label,len(records),flush=True)
    check(len(records)==84 and len(differences)==24,"all tests")
    p.st.correct(list(records.values()),"holm")
    p.st.correct(list(differences.values()),"holm")
    adjusted=p.adjusted([v["wild"] for v in records.values()])
    for (k,v),a in zip(records.items(),adjusted):
        v["wild_holm"]=float(a)
        v["wild_max"]=float((1+np.sum(maxima>=abs(v["t"])-1.e-10))/(len(signs)+1))
        if k.startswith("form.") or k.endswith((".sum",".balance",".product")) or min(v["wild_max"],v["holm"])<.1:
            key,name=k.rsplit(".",1)
            print("ROLE",k,v["n"],p.nums(v["beta"],*v["ci"],v["p"],v["holm"],v["wild"],
                    v["wild_holm"],v["wild_max"],*[w[name] for w in offsets[key].values()]))
    for k,v in differences.items():
        if k.startswith("form.") or v["p"]<.05:
            print("DIFF",k,p.nums(v["beta"],*v["ci"],v["p"],v["holm"]))
    print("TESTS",len(records),*[sum(u[k]<.05 for u in records.values())
          for k in ("holm","wild_holm","wild_max")],sum(u["holm"]<.05 for u in differences.values()))
    p.write(__file__,dict(results=records,contrasts=differences,offsets=offsets,
        seed=SEED,draws=len(signs)),["pe_family_loss","pe_wild"])


if __name__=="__main__":
    main()
