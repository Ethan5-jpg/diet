"""Check finite-resolution wild Holm decisions over 1,132 stool tests.

The original maximum-statistic tests are unchanged. Extend every row that
could still pass even if all remaining samples gave zero exceedances, plus
the triad and three named species for PE 36:3 change, to a common budget.
"""
import pe_core as p
import pe_history_precision as hp
import pe_spec_rank as rank
import numpy as np
from inventory import check

SEED=6712072


def compile_entry(data,row):
    c,x,d,z,target,g,_,labels=data
    trait,phase=row["key"].split(".")
    y=target[trait]
    w=p.precov(c,d,y,phase)
    j=row["position"]
    check(labels[j]==row["label"],"marker label")
    u,h,t=rank.st.design(w,x,d,z[:,j])
    op=hp.operator(np.c_[u,h],t[:,0],p.series(y)[phase],g)
    check(np.isclose(op[2],row["t"],rtol=1.e-9),"same reference t")
    return op,np.arange(int(g.max()+1)),abs(row["t"])-1.e-10


def refine(data,rows,first,budget,base_seed,seed=SEED):
    names=data[-2]
    nf=int(data[5].max()+1)
    hits=np.array([round(v["wild"]*(first+1))-1 for v in rows],dtype=int)
    draws=np.full(len(rows),first,dtype=int)
    lower,_=hp.bounds(hits,draws,budget)
    show=np.array([a["key"]=="pe_36:3.change" and a["position"] in names.values() for a in rows])
    active=np.flatnonzero((lower<=hp.ALPHA)|show)
    operators={j:compile_entry(data,rows[j]) for j in active}
    print("START",len(rows),len(active),budget,flush=True)
    base=2*np.random.default_rng(base_seed).integers(0,2,(first,nf),dtype=np.int8)-1
    for j,op in operators.items():
        check(sum(hp.count_exceedance(op,base[i:i+1024]) for i in range(0,first,1024))==hits[j],
              "initial count")
    gen=np.random.default_rng(seed)
    for step,b in enumerate(range(first,budget,2048)):
        signs=2*gen.integers(0,2,(min(2048,budget-b),nf),dtype=np.int8)-1
        for j,op in operators.items():
            hits[j]+=hp.count_exceedance(op,signs)
        if (step+1)%200==0:
            print("DRAWS",b+len(signs),flush=True)
    draws[active]=budget
    low,high=hp.bounds(hits,draws,budget)
    check(np.array_equal(low<=hp.ALPHA,high<=hp.ALPHA),"exact decisions")
    a,b=hp.intervals(hits,draws,2)
    result=[]
    for j,q in enumerate(rows):
        v=dict(key=q["key"],position=q["position"],label=q["label"],draws=int(draws[j]),
               hits=int(hits[j]),decision=bool(high[j]<=hp.ALPHA),
               holm_bounds=[float(low[j]),float(high[j])],mc_holm_interval=[float(a[j]),float(b[j])])
        if j in operators:
            v["wild"]=float((hits[j]+1)/(budget+1))
            print("RANK",v["key"],v["label"],v["hits"],v["wild"],p.nums(low[j],high[j],a[j],b[j]))
        result.append(v)
    print("TOTAL",len(rows),len(operators),sum(high<=hp.ALPHA),sum(a<=hp.ALPHA),flush=True)
    return dict(rows=result,seed=seed,first=first,budget=budget,base_seed=base_seed)


def main():
    p.prepare()
    old=p.result("pe_spec_rank")
    records=old["results"]
    check(len(records)==1132 and old["draws"]==19999 and old["seed"]==rank.wild.SEED,"ranking family")
    data=rank.data(p.cohort())
    result=refine(data,records,old["draws"],hp.STAGES[-1],old["seed"])
    p.write(__file__,result,["pe_spec_rank"])


if __name__=="__main__":
    main()
