"""Exchange both diaries and both stools around the same follow-up DXA.

Require diary1 < stool1 < DXA < diary2 < stool2. Compare all four
combinations holding the outcome and participants fixed. Earlier serum and
CGM are negative timing comparators. Later exposures may reflect responses
to an exam, and the two distances to the exam need not agree. This test is
a diagnostic of time specificity, not a difference-in-differences design.
    python -B profiles/fiber_reversal.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_clock_swap as swap
import fiber_lag as lag
import fiber_preexposure as h
import fiber_anchor as a
import fiber_forward as f
import fiber_partition as p
import fiber_coverage as co
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from paths import clipped, zscore, adjusted

OUT=WORK/"fiber_reversal"
CHOICES={"pre":(0,0),"post_stool":(0,1),"post_diary":(1,0),"post_both":(1,1)}
MODELS=("calendar","size","extended")


def ordered(t,scan):
    return (t["first"].le(t["last"])&t["last"].lt(t.gut_date)&t.gut_date.lt(scan)
            &scan.lt(t.r_first)&t.r_first.le(t.r_last)&t.r_last.lt(t.r_gut_date)
            &t.r_ordered.eq(True)&t.r_gap.ge(365)&t.r_fiber.notna()&t.m2.notna())


def compare(c,x,m,y,g):
    nf=int(g.max())+1
    check(x.shape==m.shape==(len(y),2) and y.shape[1]==len(h.Y),"design")
    fits={k:co.effects(c,x[:,i],m[:,j],y,g,nf) for k,(i,j) in CHOICES.items()}
    rows={k:{} for k in h.Y}
    for key,r in fits.items():
        u,b,v,w,prob=r
        for j,tag in enumerate(h.Y):
            rows[tag][key]=dict(a=float(u[j]),b=float(b[j]),value=float(u[j]*b[j]),
                                p=float(prob[j]),se=float(np.linalg.norm(v[:,0]*b[j]+u[j]*w[:,j])))
        if key=="pre":
            continue
        gap,influence=co.contrast(fits["pre"],r)[0]
        for j,tag in enumerate(h.Y):
            rows[tag]["minus_"+key]=co.precision(gap[j],influence[:,j],nf)
    return rows


def estimate(t,cal):
    z=cal["fatmass"].loc[t.index]
    order=ordered(t,z.later_date)
    check((~order|swap.temporal(t,z,"before_repeat_diary")).all(),"repeat calendar")
    t=t.loc[order]
    z=z.loc[t.index]
    g,units=pd.factorize(t[FAM])
    check(len(units)>=f.MIN,"ordered support")
    raw=t[["fiber","r_fiber","m_fwd","m2"]].to_numpy(float)
    x,m=np.split(zscore(clipped(raw)),2,axis=1)
    dx=p.components(np.column_stack([cal[k].later.loc[t.index] for k in p.MEASURES]))[0]
    y=zscore(np.column_stack([clipped(t[["score_lipid","score_cgm"]].to_numpy(float)),dx[:,2:4]]))
    cov=a.cov_blocks(t,z,"with_cgm")
    days=np.column_stack([(t.gut_date-t["last"]).dt.days,(z.later_date-t.gut_date).dt.days,
                          (t.r_first-z.later_date).dt.days,(t.r_gut_date-t.r_last).dt.days])
    ext=np.column_stack([clipped(t[p.NUT].to_numpy(float)),t[s.BEHAV+s.MED].to_numpy(float)])
    des=(cov["common"],cov["size"],np.column_stack([cov["size"],ext]))
    rows={key:compare(np.column_stack([c,days[:,2:]/30]),x,m,y,g)
          for key,c in zip(MODELS,des,strict=True)}
    tests=[item for blocks in rows.values() for page in blocks.values() for item in page.values()]
    check(len(tests)==len(MODELS)*len(h.Y)*(2*len(CHOICES)-1),"complete contrasts")
    for v,q in zip(tests,adjusted([w["p"] for w in tests]),strict=True):
        v["holm"]=float(q)
    return dict(n=len(t),nf=len(units),days=np.median(days,axis=0).tolist(),planned=len(tests),
                repeat=[float(np.corrcoef(v.T)[0,1]) for v in (x,m)],panels=rows)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=swap.OUT/"estimates.json"
    prior=h.OUT/"estimates.json"
    for path,module in [(parent,swap),(prior,h)]:
        check(s.get(path)["code"]==sha(Path(module.__file__)),"time anchors")
    d,cal,tr,ev,ab,model=f.input_data()
    d=lag.repeat(d,ev,model)
    t,meta=a.anchors(d,tr,ev,ab)
    check(meta==s.get(prior)["profiles"],"reference profiles")
    z=cal["fatmass"].loc[t.index]
    result=estimate(t.loc[a.eligible(t,z,"with_cgm")&p.support(d,cal).loc[t.index]],cal)
    print("REVERSAL",result["n"],result["nf"],result["days"],result["repeat"],result["planned"])
    for k,tab in result["panels"].items():
        for tag,tests in tab.items():
            print(k,tag," ".join("%+.4f/%.3g"%(tests[key]["value"],tests[key]["holm"]) for key in CHOICES))
            diff=tests["minus_post_both"]
            print("pre - post",round(diff["value"],4),np.round(diff["ci"],4),round(diff["holm"],5))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),preexposure=sha(prior),**result))
    print("REVERSAL VERIFIED",sha(dest))


if __name__=="__main__":
    main()
