"""Resolve Monte Carlo granularity for the original 1,440 wild-t hypotheses.

The 19,999-draw floor exceeds .05/1440. Preserve those signs and all
original tests. Use a fixed 1,999,999-draw reference. For computational
savings skip remaining draws only if even zero additional exceedances
cannot produce a Holm rejection. Monotone Holm bounds certify the exact
fixed-budget decisions without treating a stopped count as a P value.
"""
import pe_core as p
import pe_history_scope as scope
import numpy as np
import pandas as pd
from scipy.stats import beta
from inventory import check

STAGES=(19999,99999,399999,999999,1999999)
SEED=3500711
ALPHA=.05


def operator(c,v,y,g):
    """Linear maps from family signs to the numerator and cluster scores."""
    n=len(g)
    nf=int(g.max())+1
    block=np.eye(nf)[g]
    q=p.orthogonal(c)
    w=v-q@(q.T@v)
    null=y-q@(q.T@y)
    columns=null[:,None]*block
    num=w@columns
    errors=columns-q@(q.T@columns)-np.outer(w,num)/(w@w)
    adj=np.sqrt(nf/(nf-1.)*(n-1.)/(n-q.shape[1]-1.))
    den=(block.T@(w[:,None]*errors))*adj
    t=(w@y)/np.linalg.norm(block.T@(w*(null-w*(w@y)/(w@w))))/adj
    return num,den,t


def draw_t(op,signs):
    num,den,_=op
    score=signs@den.T
    return (signs@num)/np.sqrt(np.einsum("ij,ij->i",score,score))


def compile_row(r,inputs,key,row):
    foods,markers,traits=inputs
    food,trait,label,model,clock,role=key.split(".")
    a=foods[food]
    pair=traits[trait]
    ok=np.isfinite(a)&np.isfinite(pair).all(1)
    d=r.d[ok]
    g,families=pd.factorize(r.g[ok])
    x=p.io.dosage(a[ok])
    z=p.io.dosage(np.log1p(markers[label][ok]/.0001))
    y=p.scaled(pair[ok])
    c=r.controls["basic"][ok] if model=="basic" else r.c[ok]
    if model!="shared":
        c=np.c_[c,c*d[:,None]]
    q=p.precov(c,d,y,clock)
    u=x*z
    other,target={"no":(u*d,u*(1-d)),"yes":(u*(1-d),u*d),"gap":(u,u*d)}[role]
    op=operator(np.c_[q,d,x,z,x*d,z*d,other],target,p.series(y)[clock],g)
    check(np.isclose(op[2],row["t"],rtol=1.e-9) and len(d)==row["n"],"observed "+key)
    return op,families,abs(row["t"])-1.e-10


def count_exceedance(entry,signs):
    op,index,threshold=entry
    s=signs[:,index].astype(float,order="C")
    v=draw_t(op,s)
    check(np.isfinite(v).all(),"finite draws")
    return int(np.count_nonzero(np.abs(v)>=threshold))


def bounds(hits,draws,budget):
    """Coordinates bound any completion of the fixed-length MC run."""
    check(np.all((0<=hits)&(hits<=draws)&(draws<=budget)),"count range")
    low=p.adjusted((hits+1)/(budget+1))
    high=p.adjusted((hits+1+budget-draws)/(budget+1))
    return np.asarray(low),np.asarray(high)


def intervals(hits,draws,looks):
    """Bound conditional tail probabilities across all tests and looks."""
    eps=.05/(2*len(draws)*looks)
    lo=beta.ppf(eps,np.maximum(hits,1),draws-hits+1)
    hi=beta.isf(eps,hits+1,np.maximum(draws-hits,1))
    lo[hits==0]=0
    hi[hits==draws]=1
    return np.asarray(p.adjusted(lo)),np.asarray(p.adjusted(hi))


def fixed_reports(rows,keys):
    # Complete all initially maximum-significant rows and the focal
    # shared/baseline contrasts regardless of interim ranks.
    return np.array([rows[k]["wide_max"]<.05 or
        (k.startswith(scope.FORM+"."+scope.TRAIT+".T.") and k.endswith(".gap")
         and k.split(".")[4] in ("change","conditioned")) for k in keys])


def refine(rows,nf,make,stages=STAGES,seed=SEED):
    keys=sorted(rows)
    reports=fixed_reports(rows,keys)
    budget=stages[-1]
    first=stages[0]
    hits=np.rint(np.array([rows[k]["wild"] for k in keys])*(first+1)).astype(int)-1
    draws=np.full(len(keys),first,dtype=int)
    check(np.allclose((hits+1)/(first+1),[rows[k]["wild"] for k in keys]),"first counts")
    base=2*np.random.default_rng(scope.hs.SEED).integers(0,2,size=(first,nf),dtype=np.int8)-1
    rng=np.random.default_rng(seed)
    cache={}
    schedule=[]
    for start,end in zip(stages,stages[1:]):
        lo,_=bounds(hits,draws,budget)
        active=np.flatnonzero((lo<=ALPHA)|reports)
        check(np.all(draws[active]==start),"continuous prefixes")
        schedule.append([int(end),len(active)])
        print("REFINE",start,end,len(active),flush=True)
        for j in active:
            if j not in cache:
                entry=make(keys[j])
                replay=sum(count_exceedance(entry,base[i:i+1024]) for i in range(0,len(base),1024))
                check(replay==hits[j],"prefix agreement "+keys[j])
                cache[j]=entry
        for b in range(start,end,2048):
            signs=2*rng.integers(0,2,size=(min(2048,end-b),nf),dtype=np.int8)-1
            for j in active:
                hits[j]+=count_exceedance(cache[j],signs)
        draws[active]=end
    lower,upper=bounds(hits,draws,budget)
    check(np.array_equal(lower<=ALPHA,upper<=ALPHA),"exact Holm decisions")
    low_mc,high_mc=intervals(hits,draws,len(stages))
    output={}
    for j,k in enumerate(keys):
        complete=bool(draws[j]==budget)
        row=dict(draws=int(draws[j]),hits=int(hits[j]),complete=complete,
                 holm_bounds=[float(lower[j]),float(upper[j])],
                 decision=bool(upper[j]<=ALPHA),
                 mc_holm_interval=[float(low_mc[j]),float(high_mc[j])])
        if complete:
            row["wild"]=float((hits[j]+1)/(budget+1))
        if reports[j] or lower[j]<=ALPHA or low_mc[j]<=ALPHA:
            print("TAIL",k,draws[j],hits[j],row.get("wild","partial"),
                  p.nums(lower[j],upper[j],low_mc[j],high_mc[j]),flush=True)
        output[k]=row
    print("DECISIONS",len(keys),sum(draws==budget),sum(upper<=ALPHA),
          sum(high_mc<=ALPHA),sum(low_mc<=ALPHA),flush=True)
    return dict(rows=output,seed=seed,stages=list(stages),schedule=schedule)


def main():
    p.prepare()
    old=p.result("pe_history_scope")
    rows=old["rows"]
    check(old["draws"]==STAGES[0] and len(rows)==1440 and old["seed"]==scope.hs.SEED,
          "same family and prefix")
    r=p.cohort()
    inputs=scope.inputs(r)
    data=refine(rows,r.nf,lambda k:compile_row(r,inputs,k,rows[k]))
    p.write(__file__,data,["pe_history_scope"])


if __name__=="__main__":
    main()
