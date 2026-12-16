"""Compare two lipid and three glucose outcomes on one shared sample per group.

All profiles are fitted in discovery families only, targeting the same exposure's
out-of-fold microbial score. Their signs are arbitrary. We compare magnitudes by
joint intervals on signed sums and differences. No extra outcome selection.
Run with python -B profiles/paired.py in a workspace containing the sweep.
"""
from pathlib import Path
import itertools
import os

import lipid_sets as lip
import sweep as s
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from paths import bootstrap, clipped, many, orthogonal, zscore
from scores import confounders
from panel_ranks.ranks import inference

LABELS=("lipid_profile","equal_TAG","CGM_profile","meanCGM","MAG")
FITS=tuple(itertools.product(s.X_NAMES,s.METHOD,s.MODEL))
DRAWS=9999
TARGET=WORK/"paired_profiles"


def aligned(train, y, held, yy, weights):
    check(held.index.equals(yy.index) and train.index.equals(y.index),"input order")
    check(not len(train.index.intersection(held.index)), "role leak")
    groups=lip.sets(y.filter(regex="^lipid:"))
    ta,tf=lip.ranked_groups(y,yy,{"tag":groups["mean_tag"]})["tag"]
    match=s.common_rows(held)&held.device.notna().to_numpy()
    check(np.allclose(held.meanCGM,yy.meanCGM,equal_nan=True)
          and np.allclose(held.mag,yy["cgm:cgm_mag"],equal_nan=True),"CGM alignment")
    data={}
    ref=None
    for x in s.X_NAMES:
        l,lf=s.score_profile(yy,weights[("lipid",x)])
        c,cf=s.score_profile(yy,weights[("cgm",x)])
        a=np.column_stack([l,ta,c,held.meanCGM,held.mag])
        match &= np.isfinite(a).all(1)
        data[x]=a
        f=np.column_stack([lf,tf,cf])
        if ref is not None:
            check(np.array_equal(f,ref),"coverage differs across exposures")
        ref=f
    return match,ref,data


def models(t, fraction, data, seed, draws=DRAWS):
    g, fams = pd.factorize(t[FAM])
    check(len(fams)>=s.MIN_FAMILIES and g.min()>=0,"insufficient family support")
    check(all(np.isfinite(v).all() for v in data.values()), "missing outcome")
    c=np.column_stack([confounders(t,np.ones(len(t),bool),device=True), fraction])
    fits,estimates,cube=[],[],[]
    for x,method,model in FITS:
        q=orthogonal(c if model=="basic" else np.column_stack([c,s.extra(t,x)]))
        v=zscore(clipped(np.column_stack([t[x],t[x+"_"+method],data[x]])))
        r=many(q,v[:,0],v[:,1],v[:,2:],g)
        # The same random seed on the identical vector of families couples every draw.
        b=bootstrap(q,v,g,draws,seed)["ab"]
        cube.append(np.vstack([r["ab"],b]))
        estimates.append(dict(a=float(r["a"]),b=r["b"].tolist(),ab=r["ab"].tolist(),
                              ci=np.quantile(b,[.025,.975],axis=0).T.tolist(),joint=r["joint"].tolist()))
        fits.append("_".join((x,method,model)))
    return np.stack(cube,axis=1),fits,estimates


def summarize(cube,fits,estimates):
    check(len(fits)==len(estimates)==len(set(fits))==len(FITS),"fitted settings")
    check(cube.shape[1:]==(len(FITS),len(LABELS)), "contrast matrix")
    crit,results=inference(cube,.975)
    by_fit={}
    for name,est,item in zip(fits,estimates,results,strict=True):
        check(np.allclose(est["ab"],cube[0,fits.index(name)]), "point mismatch")
        by_fit[name]=dict(estimate=est,**item)
    return dict(critical=crit,comparisons=len(FITS)*len(LABELS)*(len(LABELS)-1),fits=by_fit)


def common_edges(results):
    common=[]
    r,o=[results[j]["fits"] for j in s.EVAL]
    for name,v in r.items():
        edges=np.asarray(v["edges"]) & np.asarray(o[name]["edges"])
        common.extend([[name,LABELS[i],LABELS[j]] for i,j in zip(*np.nonzero(edges))])
    return common


def main():
    os.umask(0o077)
    check(not TARGET.exists(),"new workspace required")
    check(s.check_dirs()==s.get(s.SAVETO/"checks.json")["code"], "screen version")
    s.integrity.verify(s.STUDY/"panel_ranks")
    d=s.joined()
    tr=d.loc[d.role.eq("discovery")]
    y=s.training_panel(tr)
    weights=s.learn(tr,y)
    check(s.fingerprint(weights)==s.get(s.SAVETO/"checks.json")["recipe"], "training changed")
    held,n,taxa=s.evaluation_scores(d)
    names=[k for k in y if s.group(k) in ["lipid","cgm"]]
    yy=s.assemble(held,names)
    ok,frac,data=aligned(tr,y,held,yy,weights)
    results={}
    for j,role in enumerate(s.EVAL):
        use=held.role.eq(role).to_numpy()&ok
        sample=held.loc[use]
        nf=sample[FAM].nunique()
        print(role,len(sample),nf,flush=True)
        cube,labels,estimates=models(sample,frac[use],{k:v[use] for k,v in data.items()},20261292+j)
        r=summarize(cube,labels,estimates)
        r.update(n=len(sample),families=int(nf))
        results[role]=r
        print(role,r["comparisons"],"signed contrasts",r["critical"])
        for name,fit in r["fits"].items():
            edges=np.transpose(np.where(np.array(fit["edges"])))
            print(name," ".join("%+.5f"%u for u in fit["estimate"]["ab"]),edges.tolist(),flush=True)
    shared=common_edges(results)
    print("SHARED",shared)
    TARGET.mkdir(mode=0o700)
    p=TARGET/"results.json"
    write(p,dict(code=sha(Path(__file__)),parent=sha(s.SAVETO/"checks.json"),
                 labels=LABELS,draws=DRAWS,results=results,shared=shared))
    print("PAIRS VERIFIED",sha(p))


if __name__=="__main__":
    main()
