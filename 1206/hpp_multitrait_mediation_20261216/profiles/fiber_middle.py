"""Place a named phenotype between CGM and BOTH serum and DXA.

Require the same people, microbial direction, scale rule and design in all
four regressions. Entry values must coincide with the serum draw and later
values with the DXA scan. Include earlier body size only for later candidates.
The clocks still differ across anchors. Effects at entry are timing controls.
A nonzero pathway and separation from all three anchors are distinct tests.
    python -B profiles/fiber_middle.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_anchor as a
import fiber_brackets as b
import fiber_markers as m
import fiber_forward as f
import fiber_partition as p
import fiber_preexposure as h
import numpy as np
import pandas as pd
from inventory import WORK, FAM, check, sha, write
from paths import adjusted, clipped, zscore, many, grouped, orthogonal
from attenuation import associations

OUT=WORK/"fiber_middle"
COMPARISONS=((1,0),(2,1),(3,1))
MODELS=dict(entry=("common","diet"),later=("common","diet","full"))


def restrict(t,cal,k,period):
    obs,day=m.dated(cal,k,period)
    when=t.serum_day if period=="entry" else cal["fatmass"].later_date.loc[t.index]
    valid=day.reindex(t.index).eq(when)&obs.reindex(t.index).notna()
    w=t.loc[valid].assign(candidate=obs)
    check(w.candidate.notna().all(),"calendar")
    return w


def four(c,x,gut,y,group):
    """Positions in Y are CGM, named candidate, serum and DXA balance."""
    n=len(x)
    q=orthogonal(c)
    g,ids=pd.factorize(group)
    check(y.shape==(n,4) and len(ids)>=f.MIN and (g>=0).all(),"support")
    v=zscore(np.column_stack([clipped(x),clipped(gut),y]))
    point,inf=associations(q,v)
    ref=many(q,v[:,0],v[:,1],v[:,2:],g)
    ab=point[2]
    check(np.allclose(ab,ref["ab"]),"coefficient replay")
    adj=np.sqrt((n-1)/(n-q.shape[1]-2)*len(ids)/(len(ids)-1))
    u=grouped(inf[2],g,len(ids))*adj
    gaps=[b.gap(ab,u,i,j) for i,j in COMPARISONS]
    joint=float(ref["joint"][1])
    return dict(n=n,nf=len(ids),ab=ab.tolist(),se=np.linalg.norm(u,axis=0).tolist(),
                a=float(point[0,1]),b=float(point[1,1]),joint=joint,gaps=gaps,
                rank=max(joint,*[w["p"] for w in gaps]),inside=all(w["delta"]>0 for w in gaps))


def evaluate(t,cal,period):
    if t[FAM].nunique()<f.MIN:
        return {}
    z=cal["fatmass"].loc[t.index]
    dx=p.components(np.column_stack([cal[k].later.loc[t.index] for k in p.MEASURES]))[0]
    y=np.column_stack([clipped(t[["score_cgm","candidate","score_lipid"]].to_numpy(float)),dx[:,2]])
    cov=a.cov_blocks(t,z,"with_cgm")
    ext=np.column_stack([clipped(t[p.NUT].to_numpy(float)),t[s.BEHAV+s.MED].to_numpy(float)])
    designs=dict(common=cov["common"],diet=np.column_stack([cov["common"],ext]),
                 full=np.column_stack([cov["size"],ext]))
    return {name:four(designs[name],t.fiber.to_numpy(float),t.m_fwd.to_numpy(float),y,t[FAM])
            for name in MODELS[period]}


def correct(rows):
    tests=[(v,key) for group in rows.values() for v in group.values() for key in ("joint","rank")]
    planned=2*sum(map(len,MODELS.values()))*len(m.CAND)
    for (v,key),q in zip(tests,adjusted([v[k] for v,k in tests],size=planned),strict=True):
        v[key+"_holm"]=float(q)
    return planned


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=h.OUT/"estimates.json"
    other=m.OUT/"estimates.json"
    for path,module in ((parent,h),(other,m)):
        check(s.get(path)["code"]==sha(Path(module.__file__)),"source")
    d,cal,tr,ev,ab,_=f.input_data()
    t,meta=a.anchors(d,tr,ev,ab)
    check(meta==s.get(parent)["profiles"],"profile lock")
    z=cal["fatmass"].loc[t.index]
    w=t.loc[a.eligible(t,z,"with_cgm")&p.support(d,cal).loc[t.index]]
    rows={period+"."+k:evaluate(restrict(w,cal,k,period),cal,period)
          for period in MODELS for k in m.CAND}
    size=correct(rows)
    print("ORDER",len(w),size,"CGM comparator serum ratio")
    for tag,group in rows.items():
        for model,v in group.items():
            print(tag,model,v["n"]," ".join("%+.4f"%x for x in v["ab"]),
                  "inside",int(v["inside"]),"H%.4g R%.4g"%(v["joint_holm"],v["rank_holm"]))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),markers=sha(other),
                    planned=size,profiles=meta,panels=rows))
    print("MIDDLE VERIFIED",sha(dest))


if __name__=="__main__":
    main()
