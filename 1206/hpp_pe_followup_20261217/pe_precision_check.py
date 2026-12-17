"""Independent numerical check of the only unresolved Monte Carlo tail.

Freeze the food, marker, history contrast and outcome selected by the
previous numerical-precision audit. Do not screen additional endpoints.
Allocate .025 family error to the original grid across looks and .025
to one independent fixed-budget check. This controls simulation error,
not the choice of scientific hypotheses or residual confounding.
"""
import pe_core as p
import pe_history_precision as hp
import numpy as np
from scipy.stats import beta
from inventory import check

KEY="estimate.pe_36:4.T.split.change.yes"
SEED=9345704
N=49999999


def compress(entry,include):
    # Fully split nuisance and dietary slopes permit separate regression
    # equations by D. Keep the original pooled CR1 scaling in both maps.
    (u,a,t),index,cut=entry
    inside=np.isin(index,include)
    for v in (u[~inside],a[~inside],a[:,~inside]):
        check(np.linalg.norm(v)<=1.e-10*np.linalg.norm(u),"separate slopes")
    op=(u[inside],a[inside][:,inside],t)
    return op,index[inside],cut


def sample(entry,n,seed):
    op,index,cut=entry
    rng=np.random.default_rng(seed)
    hits=0
    for start in range(0,n,4096):
        s=2*rng.integers(0,2,(min(4096,n-start),len(index)),dtype=np.int8)-1
        t=hp.draw_t(op,s.astype(float))
        check(np.isfinite(t).all(),"fresh t")
        hits+=int(np.count_nonzero(np.abs(t)>=cut))
        if start>0 and start%8192000==0:
            print("AT",start+len(s),flush=True)
    return hits


def limits(h,n,eps):
    a=beta.ppf(eps,np.maximum(h,1),n-h+1)
    b=beta.isf(eps,h+1,np.maximum(n-h,1))
    return np.where(h==0,0,a),np.where(h==n,1,b)


def summarize(rows,key,hits,draws,looks):
    keys=sorted(rows)
    pos=keys.index(key)
    h=np.array([rows[k]["hits"] for k in keys])
    n=np.array([rows[k]["draws"] for k in keys])
    lo,hi=limits(h,n,.025/(2*len(keys)*looks))
    lo[pos],hi[pos]=limits(hits,draws,.025/2)
    low,high=p.adjusted(lo),p.adjusted(hi)
    q=float((hits+1)/(draws+1))
    return dict(hits=int(hits),n=draws,seed=SEED,key=key,wild=q,
                single_mc=[float(lo[pos]),float(hi[pos])],
                holm_mc=[float(low[pos]),float(high[pos])],
                bonferroni=float(min(1.,q*len(keys))),
                others_low=float(np.min(np.delete(low,pos))),
                definite=int(sum(high<=.05)),possible=int(sum(low<=.05)))


def main():
    p.prepare()
    ref=p.result("pe_history_scope")["rows"]
    old=p.result("pe_history_precision")
    rows=old["rows"]
    unresolved=[k for k,v in rows.items() if v["mc_holm_interval"][0]<=.05<v["mc_holm_interval"][1]]
    check(unresolved==[KEY] and len(rows)==1440,"only this numerical tail was unresolved")
    r=p.cohort()
    entry=hp.compile_row(r,hp.scope.inputs(r),KEY,ref[KEY])
    small=compress(entry,np.unique(r.g[r.d==1]))
    base=2*np.random.default_rng(hp.scope.hs.SEED).integers(0,2,(hp.STAGES[0],r.nf),dtype=np.int8)-1
    for j in range(0,len(base),1024):
        s=base[j:j+1024]
        a,b=[hp.draw_t(q[0],s[:,q[1]]) for q in (entry,small)]
        check(np.allclose(a,b,atol=1.e-9) and np.array_equal(abs(a)>=entry[2],abs(b)>=entry[2]),
              "original household signs")
    print("START",KEY,N,flush=True)
    hits=sample(small,N,SEED)
    out=summarize(rows,KEY,hits,N,len(old["stages"]))
    print("REFIT",out,flush=True)
    p.write(__file__,out,["pe_history_scope","pe_history_precision"])


if __name__=="__main__":
    main()
