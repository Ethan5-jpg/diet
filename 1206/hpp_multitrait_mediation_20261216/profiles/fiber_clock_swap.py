"""Use a stool after DXA as the timing comparator for a stool before DXA.

Keep initial fiber, outcome, dates and families fixed. Swap stool scores in
separate fits, then include both in a joint fit as a diagnostic. A future
sample cannot mediate the measured scan, and its inclusion is not a causal
adjustment. The timing contrast can reflect different delays or persistence.
    python -B profiles/fiber_clock_swap.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_partition as p
import fiber_forward as f
import fiber_sites as parallel
import fiber_lag as lag
import numpy as np
import pandas as pd
from scipy.stats import t as student
from inventory import FAM, WORK, check, sha, write
from paths import clipped, zscore, adjusted, orthogonal, many

OUT=WORK/"fiber_clock_swap"
KEYS=("log_ratio","log_size")
TESTS=("before","after","difference","joint_before","joint_after","joint_difference")
PANELS=("common","full","before_repeat_diary","distant_after","paired","past_dxa","change")


def compare(c,x,m,y,g):
    check(m.shape==(len(x),2),"two stools")
    nf=int(g.max())+1
    single=[parallel.parallel(c,x,m[:,[i]],y,g) for i in (0,1)]
    both=parallel.parallel(c,x,m,y,g)
    check(np.allclose(many(orthogonal(c),x,m[:,0],y,g)["ab"],single[0][2][0]),"stool replay")
    rows={}
    for j,key in enumerate(KEYS):
        def unpack(fit,i):
            a,b,ab,p,u,*_=fit
            v=dict(a=float(a[i]),b=float(b[i,j]),value=float(ab[i,j]),p=float(p[i,j]),
                   se=float(np.linalg.norm(u[i,:,j])))
            return v,u[i,:,j]
        def pair(a,b):
            u,w=a
            v,z=b
            value=u["value"]-v["value"]
            se=float(np.linalg.norm(w-z))
            check(se>1.e-10,"unidentified contrast")
            gap=dict(value=value,se=se,p=float(2*student.sf(abs(value)/se,nf-1)),
                     ci=[value+k*1.96*se for k in (-1.,1.)])
            return u,v,gap
        rows[key]=dict(zip(TESTS,(*pair(unpack(single[0],0),unpack(single[1],0)),
                                  *pair(unpack(both,0),unpack(both,1))),strict=True))
    return rows


def temporal(d,z,key):
    later=z.later_date
    gap=(d.r_gut_date-later).dt.days
    valid=(d.m_fwd.notna()&d.m2.notna()&d.r_gap.ge(365)&gap.gt(0)
           &d["last"].lt(d.gut_date)&(later-d.gut_date).dt.days.between(90,1095))
    if key=="before_repeat_diary":
        valid &= later.lt(d.r_first)&d.r_ordered.eq(True)
    if key=="distant_after":
        valid &= gap.ge(30)
    return valid


def fit(d,cal,key):
    ref="stool" if key in ("paired","past_dxa","change") else ""
    z=cal["fatmass"]
    use=p.support(d,cal,ref)&temporal(d,z,key)
    t=d.loc[use]
    g,fam=pd.factorize(t[FAM])
    details=dict(n=len(t),nf=len(fam))
    if len(fam)<f.MIN:
        return details
    blocks,sd,_=p.inputs(t,cal,ref)
    lab=key if key in ("common","past_dxa","change") else "full"
    c,y=blocks[lab]
    x=zscore(clipped(t.fiber.to_numpy(float)))
    m=zscore(clipped(t[["m_fwd","m2"]].to_numpy(float)))
    after=(t.r_gut_date-z.loc[t.index,"later_date"]).dt.days
    before=(z.loc[t.index,"later_date"]-t.gut_date).dt.days
    # Same time terms for either evaluation. The second delay is only a sensitivity adjustment.
    c=np.column_stack([c,after/365])
    target=((y-y.mean(0))/sd)[:,[p.Y.index(k) for k in KEYS]]
    tests=compare(c,x,m,target,g)
    return dict(**details,results=tests,correlation=float(np.corrcoef(m.T)[0,1]),
                days=[float(before.median()),float(after.median())])


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=lag.OUT/"estimates.json"
    base=p.OUT/"estimates.json"
    for obj,source in [(parent,lag),(base,p)]:
        check(s.get(obj)["code"]==sha(Path(source.__file__)),"comparison versions")
    d,cal,_,ev,_,model=f.input_data()
    d=lag.repeat(d,ev,model)
    rows={key:fit(d,cal,key) for key in PANELS}
    tests=[v for row in rows.values() for vals in row.get("results",{}).values() for v in vals.values()]
    size=len(PANELS)*len(KEYS)*len(TESTS)
    for v,h in zip(tests,adjusted([w["p"] for w in tests],size=size),strict=True):
        v["holm"]=float(h)
    print("SWAP",len(tests),size,TESTS)
    for key,r in rows.items():
        print(key,r["n"],r["nf"],r.get("days"),r.get("correlation"))
        for name,table in r.get("results",{}).items():
            print(name," ".join("%+.4f/%.3g"%(v["value"],v["holm"]) for v in table.values()),
                  np.round(table["difference"]["ci"],4))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),partition=sha(base),
                    parallel=sha(Path(parallel.__file__)),planned=size,panels=rows))
    print("SWAP VERIFIED",sha(dest))


if __name__=="__main__":
    main()
