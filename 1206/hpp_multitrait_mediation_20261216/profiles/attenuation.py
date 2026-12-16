"""Factorial adjustment of the UPF association in the two internal evaluation panels.

Compute the average change from adding each covariate block over every ordering.
These are regression diagnostics, not fractions mediated or causal contributions.
Inference holds the discovery fits and winsorisation limits fixed.
    python -B profiles/attenuation.py
"""
import math
import os
from pathlib import Path
import sweep as s
import lipid_sets as lip

import numpy as np
import pandas as pd
from inventory import WORK, FAM, PID, check, write, sha, raw, read, KEY, date
from paths import grouped, clipped, zscore, many, orthogonal, bootstrap
from scores import confounders

X = "upf"
BLOCKS = ("body", "nutrition", "logging", "behaviour", "medication")
SUBSETS = ("all", "minus_tag", "tag_only", "minus_both")
ROWS = ("base", "full", "change", "via_a", "via_b", *BLOCKS)
DRAWS = 19999
DEST = WORK/"upf_adjustment"


def associations(q, v):
    """Empirical influence of infinitesimal row weight, including SD-ratio derivatives."""
    n = len(v)
    x, m, y = v[:, 0], v[:, 1], v[:, 2:]
    res = v-q@(q.T@v)
    r, w, z = res[:, 0], res[:, 1], res[:, 2:]
    xx = r@r
    a = (r@w)/xx
    e = w-a*r
    ee = e@e
    check(min(xx,ee)>1.e-9, "singular model")
    b = e@z/ee
    total = r@z/xx
    err = z-r[:,None]*total-e[:,None]*b
    ia = r*e/xx + .5*a*(x*x-m*m)/(n-1)
    ib = (e/ee)[:,None]*err + .5*b*(m[:,None]**2-y**2)/(n-1)
    out = np.stack([np.full(len(b),a), b, a*b])
    inf = np.stack([np.broadcast_to(ia[:,None],ib.shape), ib, ia[:,None]*b+a*ib])
    check(np.max(np.abs(inf.sum(1)))<1.e-8, "influence derivative")
    return out,inf


def product_change(p0, p1, u0, u1):
    """Split a0*b0-a1*b1 symmetrically between the two changing coefficients."""
    a,b,prod = p0
    c,d,end = p1
    da,db,dp = u0
    dc,dd,de = u1
    first, second = (a-c)*(b+d)/2, (a+c)*(b-d)/2
    ifirst = ((da-dc)*(b+d)+(a-c)*(db+dd))/2
    isecond = ((da+dc)*(b-d)+(a+c)*(db-dd))/2
    check(np.allclose(first+second,prod-end,atol=1.e-10), "step identity")
    check(np.allclose(ifirst+isecond,dp-de,atol=1.e-10), "derivative identity")
    return first,second,ifirst,isecond


def marginal(a, count):
    """Shapley contributions to f(empty)-f(all), including negative contributions."""
    check(len(a)==2**count, "incomplete factorial")
    out = np.zeros((count,)+a.shape[1:])
    for j in range(count):
        flag = 1<<j
        for k in range(len(a)):
            if not k&flag:
                weight = 1./count/math.comb(count-1,k.bit_count())
                out[j] += weight*(a[k]-a[k|flag])
    check(np.allclose(out.sum(0),a[0]-a[-1],atol=1.e-10), "average over all orders")
    return out


def factorial(c, blocks, v, g):
    z,u = [],[]
    for mask in range(1<<len(blocks)):
        choice = [c]+[b for i,b in enumerate(blocks) if mask & (1<<i)]
        q = orthogonal(np.column_stack(choice))
        p,w = associations(q,v)
        if mask in (0,(1<<len(blocks))-1):
            ref = many(q,v[:,0],v[:,1],v[:,2:],g)
            check(np.allclose(p[2],ref["ab"],atol=1.e-10), "independent product")
        z.append(p)
        u.append(w)
    a,b = np.stack(z),np.stack(u)
    first,second,j,k = product_change(a[0],a[-1],b[0],b[-1])
    est = np.stack([a[0,2],a[-1,2],a[0,2]-a[-1,2],first,second,*marginal(a[:,2],len(blocks))])
    fun = np.stack([b[0,2],b[-1,2],b[0,2]-b[-1,2],j,k,*marginal(b[:,2],len(blocks))])
    mat = fun.transpose(1,0,2).reshape(len(v),-1)
    return est,mat,a


def build_blocks(t):
    def raw0(keys):
        x = clipped(t[keys].to_numpy(float))
        return (x-x.mean(0))/np.maximum(x.std(0),1.e-8)
    return (raw0(s.BODY), raw0([k for k in s.NUTRIENTS if k not in [X,"events"]]),
            raw0(["events"]),t[s.BEHAV].to_numpy(float),t[s.MED].to_numpy(float))


def intervals(u, seed, reps=DRAWS, quantile=.975):
    """Shared family multipliers across outcomes, samples and both fits."""
    check(np.max(abs(u.sum(0)))<1.e-7, "cluster centering")
    sig = np.sqrt((u*u).sum(0))
    check(sig.min()>1.e-12, "no variation")
    a = u/sig
    rng = np.random.default_rng(seed)
    maxima = []
    for i in range(0,reps,200):
        z = rng.standard_normal((min(200,reps-i), len(u)))
        maxima.extend(np.abs(z@a).max(1))
    return sig,float(np.quantile(maxima,quantile,method="higher"))


def inputs(d, obs, tr, grouped_sets, fit):
    recipe,b = fit
    raw, frac, keep = lip.panel(d, obs, recipe)
    index = [lip.VARIANTS.index(k) for k in SUBSETS]
    yield list(SUBSETS), raw@b[:,index], frac, keep
    v,f = lip.ranked_groups(tr,obs,{"tag":grouped_sets["mean_tag"]})["tag"]
    yield ["mean_tag"], v[:,None], f[:,None], np.isfinite(v)


def dates(d):
    a = read(raw("lipid"),KEY+["collection_date"],d)
    a = a.loc[a.cohort.eq("10k") & a.research_stage.eq("00_00_visit")]
    check(not a[PID].duplicated().any(),"more than one index lipid sample")
    x = date(a.set_index(PID).collection_date).reindex(d.index)
    valid = x.notna() & d.gut_date.notna()
    lag = (x-d.gut_date).dt.days
    return dict(n=len(d),dates=int(valid.sum()),before_stool=int(lag.lt(0).sum()),
                before_diary=int(x.lt(d["first"]).sum()),after_stool=int(lag.gt(0).sum()),
                ordered=int((lag.gt(0)&d["last"].lt(d.gut_date)).sum()),
                median_lag=float(lag.median()))


def analyse(d, obs, tr, grouped_sets, fit, seed):
    universe = pd.Index(d[FAM].unique())
    valid=s.common_rows(d)
    clusters,values,keys=[],[],[]
    details,timing={},{}
    for names,y,f,use in inputs(d,obs,tr,grouped_sets,fit):
        use = use & valid
        t = d.loc[use]
        g,units = pd.factorize(t[FAM])
        check(len(units)>=100,"inadequate sample")
        timing[names[0]]=dates(t)
        print(names[0],timing[names[0]],flush=True)
        c=np.column_stack([confounders(t,np.ones(len(t),bool)),f[use]])
        blocks=build_blocks(t)
        for method in s.METHOD:
            v=zscore(clipped(np.column_stack([t[X],t[X+"_"+method],y[use]])))
            est,mat,cube=factorial(c,blocks,v,g)
            anchors = {}
            if names[0] == "all":
                for name,q in [("base",orthogonal(c)), ("full",orthogonal(np.column_stack([c,*blocks])))]:
                    b = bootstrap(q,v,g,2499,seed)["ab"]
                    anchors[name]=np.quantile(b,[.025,.975],axis=0).T.tolist()
            u = np.zeros((len(universe),mat.shape[1]))
            pos=universe.get_indexer(units)
            check(pos.min()>=0,"unmatched family")
            u[pos] = grouped(mat,g,len(units))*np.sqrt(len(units)/(len(units)-1))
            clusters.append(u)
            values.extend(est.ravel().tolist())
            keys.extend((method,name,key) for key in ROWS for name in names)
            details[method+"_"+names[0]]=dict(n=len(t),families=len(units),columns=names,
                    coefficients=cube.tolist(),bootstrap=anchors)
    sig,crit=intervals(np.column_stack(clusters),seed+1)
    check(len(values)==len(keys)==len(sig)==2*5*len(ROWS),"multiplicity")
    results={}
    for (m,name,k),v,sd in zip(keys,values,sig,strict=True):
        u=results.setdefault(m+"_"+name,{})
        u[k]=dict(value=v,se=float(sd),ci=[float(v-1.96*sd),float(v+1.96*sd)],
                  simultaneous=[float(v-crit*sd),float(v+crit*sd)])
    return dict(details=details,estimates=results,timing=timing,critical=crit,comparisons=len(keys))

def validate(results):
    assert X=="upf"
    for fname,labels in [("classes",["mean_tag"]),("ablation",SUBSETS)]:
        p=lip.TARGET/(fname+".parquet")
        check(sha(p)==s.get(lip.TARGET/"checks.json")[fname],"input panel")
        r=pd.read_parquet(p)
        for role in s.EVAL:
            for method in s.METHOD:
                for label in labels:
                    for k,model in zip(["base","full"],s.MODEL,strict=True):
                        rows=r.loc[(r.endpoint=="lipid:"+label)&(r.x==X)&
                                   (r.model==model)&(r.method==method)]
                        val=results[role]["estimates"][method+"_"+label][k]["value"]
                        check(len(rows)==1 and abs(rows.iloc[0]["ab_"+role[0]]-val)<1.e-8,"original fit")


def main():
    os.umask(0o077)
    check(not DEST.exists(),"use new workspace")
    tr,y,d,yy=lip.data_load()
    groups=lip.sets(y)
    fits,_=lip.train_profiles(tr,y)
    results={}
    for i,role in enumerate(s.EVAL):
        mask=d.role.eq(role)
        print(role,flush=True)
        rec=analyse(d.loc[mask],yy.loc[mask],y,groups,fits[X],20263541+10*i)
        results[role]=rec
        print(role, "critical",rec["critical"])
        for name,entry in rec["estimates"].items():
            print(name," ".join("%s%+.5f%s" % (k,v["value"],"*" if np.prod(v["simultaneous"])>0 else "")
                                for k,v in entry.items()),flush=True)
    validate(results)
    DEST.mkdir(mode=0o700)
    path=DEST/"estimates.json"
    write(path,dict(source=sha(Path(__file__)),parent=sha(lip.TARGET/"checks.json"),blocks=BLOCKS,
                    draws=DRAWS,results=results))
    print("DECOMPOSED",sha(path),flush=True)


if __name__=="__main__":
    main()
