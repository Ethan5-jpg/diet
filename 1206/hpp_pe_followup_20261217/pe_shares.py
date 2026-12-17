"""Conditional attribution checks, not a partition of causal effects.

1. Split the original three-way coefficient by the three terms making up
the aggregate marker. Average each order's marginal additions, including
the common winsorization. Keep the reduced design fixed in each decomposition.
2. Use the three distinct standardized marker columns together. Split their
incremental partial R-squared over all six orders, given the same lower terms.
Shares are conditional on observed assays, definitions and calibration.
"""
import pe_core as p
import pe_stats as st
import pe_cooked as cook
import pe_vegetable as veg
import serum_refit as refit
from paths import orthogonal
from inventory import check
from itertools import permutations,combinations
import numpy as np

DRAWS=1999
SEED=716425
ORDERS=tuple(permutations(range(3)))


def allocate(f):
    # Values for each subset, represented by a bit mask.
    a=[]
    for j in range(3):
        bit=1<<j
        other=[b for b in (1,2,4) if b!=bit]
        a.append((f[bit]-f[0]+f[7]-f[7-bit])/3.+
                 sum(f[k+bit]-f[k] for k in other)/6.)
    a=np.stack(a,axis=-1)
    check(np.allclose(a.sum(-1),f[7]-f[0]),"three allocations")
    return a


def split_marker(raw):
    x=np.log1p(raw.sum(1)/1.e-4)
    lo,hi=np.quantile(x,[.01,.99])
    clipped=x.clip(lo,hi)
    sd=clipped.std(ddof=1)
    z=(clipped-clipped.mean())/sd
    sub={}
    for mask in range(8):
        a=[j for j in range(3) if mask&(1<<j)]
        sub[mask]=np.log1p(raw[:,a].sum(1)/1.e-4).clip(lo,hi)/sd
    parts=allocate(sub)
    parts-=parts.mean(0)
    check(np.allclose(parts.sum(1),z),"marker sum")
    return z,parts


def numerator(c,d,x,y,z,parts):
    main,b,w=st.design(c,x,d,z)
    v=st.residual(np.c_[main,b],np.c_[y,w])
    num=(v[:,0]*x*d)@parts
    den=v[:,1]@v[:,1]
    check(np.isclose(num.sum(),v[:,0]@v[:,1]),"partial numerator")
    return num/den


def variance(c,d,x,y,raw):
    u=p.io.dosage(np.log1p(raw/1.e-4))
    main,b,w=st.design(c,x,d,u)
    target=st.residual(np.c_[main,b],np.c_[y,w])
    r=target[:,0]
    t=target[:,1:]
    q=t.T@t
    z=t.T@r
    var=r@r
    explained={0:0.}
    for mask in range(1,8):
        j=[i for i in range(3) if mask&(1<<i)]
        a=q[np.ix_(j,j)]
        coef=np.linalg.lstsq(a,z[j],rcond=1.e-10)[0]
        explained[mask]=float(z[j]@coef/var)
    return allocate(explained)


def assess(c,d,x,y,raw):
    z,parts=split_marker(raw)
    x=p.io.dosage(x)
    vals=[]
    for adj in (c,np.c_[c,y[:,0],y[:,0]*d]):
        gap=numerator(adj,d,x,y[:,1]-y[:,0],z,parts)
        var=variance(adj,d,x,y[:,1]-y[:,0],raw)
        vals.append([gap,var])
    return np.array(vals)


def sample(r,ok,x):
    g=p.groups(r.g[ok])
    def one(rng=None):
        ix,=refit.indices([g],rng)
        i=np.flatnonzero(ok)[ix]
        return assess(r.c[i],r.d[i],x[i],p.scaled(r.y[i]),r.raw[r.sel][i])
    estimate=one()
    rng=np.random.default_rng(SEED)
    draws=np.array([one(rng) for j in range(DRAWS)])
    out={}
    for phase,j in (("change",0),("conditional",1)):
        for name,k in (("gap",0),("increment",1)):
            v=estimate[j,k]
            b=draws[:,j,k]
            win=np.argmax(b if k else -b,axis=1)
            record=st.summarize(b,v,p.LABELS)
            for i,lbl in enumerate(p.LABELS):
                record[lbl]["first"]=float(np.mean(win==i))
            delta={p.LABELS[a]+"-"+p.LABELS[b]:a for a,b in combinations(range(3),2)}
            pairs=list(combinations(range(3),2))
            diff=st.summarize(np.column_stack([b[:,a]-b[:,z] for a,z in pairs]),
                  np.array([v[a]-v[z] for a,z in pairs]),list(delta))
            out[phase+"."+name]=dict(total=float(v.sum()),rows=record,contrasts=diff)
    return out


def main():
    p.prepare()
    p.result("pe_vegetable")
    r=p.cohort()
    q=veg.daily(r.t,p.co.AWAY)
    v=veg.means(r.t,q)
    raw=np.log1p(cook.codes(r.t)[cook.COOK])
    axes={"plant":r.t.x_predicted.to_numpy(float),"cooked":raw,
          "diary":v.density.where(v.days.ge(3)).to_numpy(float),
          "vegetables":v.fiber.where(v.days.ge(3)).to_numpy(float)}
    ans={}
    for key,x in axes.items():
        ok=np.isfinite(x)
        ans[key]=rows=sample(r,ok,x)
        for k,v in rows.items():
            print(key,k,ok.sum(),p.nums(v["total"],*[t for a in v["rows"].values()
                        for t in (a["beta"],*a["ci"],a["first"])]),flush=True)
            if k.startswith("change"):
                print("DIFF",key,k,p.nums(*[t for a in v["contrasts"].values() for t in (a["beta"],*a["sim"])]))
    p.write(__file__,dict(rows=ans,draws=DRAWS,seed=SEED),["pe_vegetable"])


if __name__=="__main__":
    main()
