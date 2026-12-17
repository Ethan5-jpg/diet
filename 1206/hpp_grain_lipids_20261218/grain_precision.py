"""Recheck the joint maximum over all single-taxon interaction screens.

Freeze all 8,956 score columns without referring to which were selected.
Use independent household signs and a larger simulation. Confidence limits
here describe Monte Carlo error only, conditional on the fitted scores.
This remains a restricted-null approximation and not a new validation cohort.
"""
import gbase as g
import gassay as u
import gserum as a
import gproxy as z
import gsets as b
import grain_calibrated as cal
from gbase import check
import numpy as np
from scipy.stats import beta

SEED=732091
DRAWS=199999


def limits(n,draws):
    lo=0. if n==0 else beta.ppf(.025,n,draws-n+1)
    hi=1. if n==draws else beta.ppf(.975,n+1,draws-n)
    return [float(lo),float(hi)]


def maximum(mat,raw_count,seed,draws):
    rng=np.random.default_rng(seed)
    maxima=np.empty((draws,2))
    for start in range(0,draws,256):
        n=min(256,draws-start)
        sign=2.*rng.integers(2,size=(n,len(mat)),dtype=np.int8)-1.
        x=sign@mat
        np.square(x,out=x)
        maxima[start:start+n,0]=np.max(x[:,:raw_count],axis=1)
        maxima[start:start+n,1]=np.max(x,axis=1)
    return maxima


def main():
    g.prepare()
    ref=g.result("grain_sets")["results"]["interaction"]["singles"]
    basic=g.result("grain_serum")
    prior=g.result("grain_validate")
    proxy=g.result("grain_calibrated")["grid"]
    raw=g.result("grain_assay")["strict"]["screen"]
    v=a.inputs()
    t,q,h,c,obs=z.donor()
    check(not set(t[g.FAM])&set(v["family"]),"panel separation")
    v["x"]=v["x"].join(cal.learn(q,h,obs,v["t"],prior["info"]))
    values=u.stored(v,u.fields())[0]
    blocks=(("",values,list(raw["rows"])+list(proxy["stored"]["rows"])),
            ("recipe|",v["molecules"],list(basic["molecules"]["rows"])),
            ("classes|",v["classes"],list(basic["classes"]["rows"])+list(proxy["class"]["rows"])))
    matrices=[]
    labels=[]
    for prefix,ys,keys in blocks:
        scores,names=b.score_table(v,ys,keys,True)
        matrices.append(scores)
        labels.extend([prefix+key for key in names])
    mat=np.hstack(matrices)
    target=mat.sum(0)**2
    check(len(labels)==len(set(labels)) and set(labels)==set(ref) and
          np.allclose(target,[ref[k]["z2"] for k in labels]),"same hypothesis universe")
    print("SCORES",len(labels),flush=True)
    native=matrices[0].shape[1]
    null=maximum(mat,native,SEED,DRAWS)
    native_p=b.tail(null[:,0],target)
    all_p=b.tail(null[:,1],target)
    rows={}
    for j in np.argsort(-target):
        k=labels[j]
        val=dict(p=float(all_p[j]),previous=ref[k]["maximum"])
        if j<native:
            val["native_p"]=float(native_p[j])
        if val["p"]<=.20:
            val["mc"]=limits(round(val["p"]*(DRAWS+1))-1,DRAWS)
            print("MC",k,g.show(val["previous"],val["p"],*val["mc"],val.get("native_p",1.)))
        rows[k]=val
    print("PASSING",int((native_p[:native]<.05).sum()),int((all_p<.05).sum()))
    g.write(__file__,dict(rows=rows,draws=DRAWS,seed=SEED),
            ["grain_sets","grain_serum","grain_validate","grain_calibrated","grain_assay"])


if __name__=="__main__":
    main()
