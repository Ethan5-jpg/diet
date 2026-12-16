"""Central body proportions on the same examinations at both time points.

Distinguish waist/height and waist/hip. Use matched waist, hip, height and
BMI in the comparisons, log contrasts to recover their constituent effects,
and early size as a sensitivity check. No future covariates are included.
Separate pre-diary and pre-stool windows. The two windows overlap.
    python -B profiles/fiber_waist.py
"""
import os
from pathlib import Path
import sweep as s
import fiber_forward as f
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from paths import many, orthogonal, clipped, zscore, adjusted

OUT=WORK/"fiber_waist"
MEASURES=("waist","hip","height","bmi")
Y=(*MEASURES,"waist_height","waist_hip")
TIMES=("stool","diary")
CLOCKS=("prior","later","change","past","prior_size")
DESIGNS=("core","diet")


def paired(d,cal,ref):
    ok=d.m_fwd.notna()&d[s.NUTRIENTS+s.BEHAV+s.MED].notna().all(1)
    for name in (ref,"later"):
        day=cal["waist"][name+"_date"]
        for k in MEASURES:
            ok &= cal[k][name].gt(0)&cal[k][name+"_date"].eq(day)
    return d.loc[ok]


def transform(raw):
    check(raw.shape[0]==2 and raw.shape[-1]==4 and (raw>0).all(),"size fields")
    v=clipped(np.log(raw.reshape(-1,4))).reshape(raw.shape)
    result=np.concatenate([v,v[:,:,[0]]-v[:,:,[2]],v[:,:,[0]]-v[:,:,[1]]],axis=2)
    scale=result[1].std(0,ddof=1)
    return (result-result.mean(1,keepdims=True))/scale,scale


def estimate(c,x,m,y,g,scale,fiber_sd):
    past,later=y
    result={}
    def extract(w,i):
        return dict(a=float(w["a"]),b=float(w["b"][i]),ab=float(w["ab"][i]),
                    log_per5=float(5*w["ab"][i]*scale[i]/fiber_sd),
                    p=float(w["joint"][i]),se=float(w["sab"][i]))
    for name,v in zip(CLOCKS[:3],(past,later,later-past),strict=True):
        w=many(orthogonal(c),x,m,v,g)
        natural=w["ab"]*scale
        check(np.allclose(natural[0]-natural[[2,1]],natural[[4,5]]),"contrast identity")
        result[name]={k:extract(w,j) for j,k in enumerate(Y)}
    size=zscore(past[:,:4])
    for name in CLOCKS[3:]:
        row=result[name]={}
        for j,k in enumerate(Y):
            more=past[:,j] if name=="past" else np.column_stack([size,size**2])
            q=orthogonal(np.column_stack([c,more]))
            row[k]=extract(many(q,x,m,later[:,[j]],g),0)
    for k in Y:
        check(abs(result["later"][k]["ab"]-result["prior"][k]["ab"]-result["change"][k]["ab"])<1.e-8,
              "change identity")
    return result


def analyze(d,cal,ref):
    t=paired(d,cal,ref)
    g,ids=pd.factorize(t[FAM])
    info=dict(n=len(t),nf=len(ids))
    if len(ids)<f.MIN:
        return info
    z=cal["waist"].loc[t.index]
    info["days"]=[float(v.dt.days.median()) for v in
                  (t.gut_date-z[ref+"_date"],z.later_date-t.gut_date)]
    raw=np.stack([np.column_stack([cal[k].loc[t.index,period] for k in MEASURES])
                  for period in (ref,"later")])
    y,scale=transform(raw)
    data=clipped(t[["fiber","m_fwd"]].to_numpy(float))
    x,m=zscore(data).T
    sd=float(data[:,0].std(ddof=1))
    core=f.covariates(t,z,ref)
    nutrients=[k for k in s.NUTRIENTS if k!="fiber"]
    ext=np.column_stack([core,clipped(t[nutrients].to_numpy(float)),t[s.BEHAV+s.MED].to_numpy(float)])
    tests={key:estimate(c,x,m,y,g,scale,sd) for key,c in zip(DESIGNS,(core,ext),strict=True)}
    return dict(**info,tests=tests,scale=scale.tolist(),fiber_sd=sd)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=f.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(f.__file__)),"visit definition")
    d,cal,*_=f.input_data()
    results={k:analyze(d,cal,k) for k in TIMES}
    tests=[v for page in results.values() for design in page.get("tests",{}).values()
           for row in design.values() for v in row.values()]
    size=len(TIMES)*len(Y)*len(DESIGNS)*len(CLOCKS)
    for w,h in zip(tests,adjusted([v["p"] for v in tests],size=size),strict=True):
        w["holm"]=float(h)
    print("PLANNED",size,"fit",len(tests),Y)
    for ref,row in results.items():
        print(ref,row["n"],row["nf"],row.get("days"))
        for name,clock in row.get("tests",{}).items():
            for k,r in clock.items():
                print(ref,name,k," ".join("%+.4f/%.3g"%(v["ab"],v["holm"]) for v in r.values()))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),planned=size,results=results))
    print("WAIST VERIFIED",sha(dest))


if __name__=="__main__":
    main()
