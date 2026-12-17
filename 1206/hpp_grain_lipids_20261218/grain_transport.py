"""Refit both equations in independently resampled families.

Keep the selection of questions, lipids and taxa fixed. Resample the entire
serum panel including incomplete assays. Recompute clipping and scaling in
each paired subset, then transport those units to unrelated source families.
Report both ordinary products and conditional products at low and high X.
These are unadjusted post-selection intervals for sensitivity analysis.
"""
import gbase as g
import gbridge as d
import gserum as a
import gassay as u
import gmed as med
from gbase import p,check
import numpy as np

CASES=("pce","pc","whole","oat","behenic","coq")
DRAWS=4999
SEED=459108
METRICS=("external","paired","gap","b","interaction","ab","internal_ab",
         "index","internal_index","at_low","at_high","internal_low","internal_high")


def paired_rows(v,key,y=None):
    xm=np.c_[v["x"][key].to_numpy(float),v["logs"]]
    ok=np.isfinite(xm).all(1)
    if y is not None:
        ok&=np.isfinite(y).all(1)
    return xm,ok,v["c"],y


def refit(target,donor,i,j,binary):
    tx,tok,tc,ty=target
    sx,sok,sc,_=donor
    i,j=i[tok[i]],j[sok[j]]
    if min(tx[i].std(0))<1.e-9 or ty[i,1].std()<1.e-9:
        return
    t,s=d.common(tx[i],sx[j],np.array([not binary,True,True]))
    x,m=t[:,0],t[:,1:]
    q=p.orthogonal(tc[i])
    vals=np.c_[x,p.scaled(ty[i]),m,x[:,None]*m]
    z=vals-q@(q.T@vals)
    if np.linalg.matrix_rank(z[:,[0,1,3,4,5,6]])!=6:
        return
    paired=z[:,0]@z[:,3:5]/(z[:,0]@z[:,0])
    b=np.linalg.lstsq(z[:,[0,1,3,4]],z[:,2],rcond=1.e-10)[0][-2:]
    opt=np.linalg.lstsq(z[:,[0,1,3,4,5,6]],z[:,2],rcond=1.e-10)[0]
    inter=opt[-2:]
    lo,hi=(x.min(),x.max()) if binary else (-.5,.5)
    at_low=opt[2:4]+lo*inter
    at_high=opt[2:4]+hi*inter
    design=np.c_[sc[j],s[:,0]]
    ext=np.linalg.lstsq(design,s[:,1:],rcond=1.e-10)[0][-1]
    arr=np.stack([ext,paired,paired-ext,b,inter,ext*b,paired*b,ext*inter,paired*inter,
                  ext*at_low,ext*at_high,paired*at_low,paired*at_high])
    return np.c_[arr,arr.sum(1),arr[:,0]-arr[:,1]]


def run(target,source,prior,tag):
    key,lipid=d.CASES[tag]
    t=paired_rows(target,key,target["molecules"][lipid])
    s=paired_rows(source,key)
    def draw(i,j):
        return refit(t,s,i,j,key in a.CHOICES)
    base=draw(np.arange(len(t[0])),np.arange(len(s[0])))
    orig=prior[tag+".single."+key]
    for j,k in enumerate(g.SPECIES):
        q=orig["indirect"][k]
        w=orig["index"][k]
        check(np.allclose(base[:9,j],[q["external"]["beta"],q["a"]["beta"],
              q["a"]["beta"]-q["external"]["beta"],q["b"]["beta"],w["b"]["beta"],
              q["value"],q["paired"],w["value"],w["paired"]]),"two-panel point estimates")
    ht=med.si.resampler(p.groups(target["family"]))
    hs=med.si.resampler(p.groups(source["family"]))
    rng=np.random.default_rng(SEED)
    vals=[]
    for i in range(DRAWS):
        v=draw(ht(rng),hs(rng))
        if v is not None:
            vals.append(v)
    check(len(vals)>=.98*DRAWS,"independent bootstrap")
    lo,hi=np.quantile(vals,[.025,.975],axis=0)
    out={}
    for j,k in enumerate((*g.SPECIES,"sum","difference")):
        row={name:dict(beta=float(base[i,j]),ci=[float(lo[i,j]),float(hi[i,j])])
             for i,name in enumerate(METRICS)}
        out[k]=row
        if k in g.SPECIES:
            print("DUAL",tag,k,orig["n"],orig["donors"],len(vals),
                  *[med.contrast(row[m]) for m in ("ab","index","at_low","at_high","gap")],flush=True)
    return dict(n=orig["n"],donors=orig["donors"],valid=len(vals),rows=out)


def main():
    g.prepare()
    prior=g.result("grain_bridge")
    v=a.inputs()
    v["molecules"].update(u.readings(v["t"],["pc_40:8","coenzyme_q10"]))
    source=d.donor(v)
    out={tag:run(v,source,prior,tag) for tag in CASES}
    g.write(__file__,dict(draws=DRAWS,seed=SEED,results=out),["grain_bridge"])


if __name__=="__main__":
    main()
