"""Time-order controls for the matched serum/CGM dietary contrast.

Repeat the matched projections in ordinary calendar strata. Separately use
routine triglycerides and glucose measured together before the first diary
and 90-1095 days after stool, requiring the same people at both times.
The routine tests are different endpoints from lipidomics and CGM.
    python -B profiles/contrast_time.py
"""
from pathlib import Path
import os
import contrast_boot as cb
import complexity as c
import sweep as s
import time_panel as tp
import numpy as np
import pandas as pd
from inventory import WORK,KEY,FAM,PID,sha,check,write,read,raw,date
from scores import confounders
from paths import adjusted,clipped,grouped,many,orthogonal,zscore

OUT=WORK/"contrast_time"
STAGES=("past","future","forward","change")
ANALYTES=("tg","glu")
STRATA=("all","prior_both","early_lipid","ordered_both")
SEED=598712


def calendar(d,day):
    """Use qualified CGM days on the selected connection. Ties are not ordered."""
    check(d.index.equals(day.index) and d.index.is_unique,"alignment")
    check(not d.startCGM.gt(d.endCGM).any() and not d["first"].gt(d["last"]).any(),"dates")
    diary=d["last"].lt(d.gut_date)
    valid=day.notna()&d.gut_date.notna()
    valid_cgm=d.startCGM.notna()&d.endCGM.notna()&d.gut_date.notna()
    before=day.lt(d.gut_date)
    early=day.lt(d["first"])
    after=day.gt(d.gut_date)
    cg0=valid_cgm&d.endCGM.lt(d.gut_date)
    cg1=valid_cgm&d.startCGM.gt(d.gut_date)
    common=diary&before&cg0
    return pd.DataFrame(dict(all=True,diary_prior=diary,lipid_valid=valid,
        lipid_prior=before,lipid_tied=day.eq(d.gut_date),lipid_later=after,
        lipid_before_diary=early,ordered_lipid=diary&after,cgm_valid=valid_cgm,
        cgm_prior=cg0,cgm_later=cg1,ordered_cgm=diary&cg1,prior_both=common,
        early_lipid=common&early,ordered_both=diary&after&cg1),index=d.index)


def projections(inputs,d):
    micro,raw_y,train,hold,_,_,valid,test,families,roles=inputs
    n=len(families)
    for role,(idx,_) in roles.items():
        check(np.array_equal(idx,np.flatnonzero(d.role.eq(role))),"role order")
    check(np.array_equal(d[cb.FIELDS].to_numpy(float),micro[-1][n:]),"diet order")
    ids=np.arange(n)
    axes,_=cb.fit_microbe(*micro,ids)
    v,w=[cb.transform(t,ids) for t in raw_y]
    values={}
    for k,name in enumerate(c.BOUNDS):
        z=zscore(clipped(axes[:n,k][valid]))
        cc=np.column_stack([train[valid],z[:,:2]])
        left,right,_,_=c.train(v[:n][valid],w[:n][valid],z[:,2],cc,[])
        y=np.column_stack([v[n:]@left[:,1],w[n:]@right[:,1]])
        values[name]=(axes[n:,k],y)
    return values,hold,test


def timed(d,day,scores,reference):
    values,hold,test=scores
    flags=calendar(d,day)
    out={}
    for role in s.EVAL:
        eligible=test & d.role.eq(role).to_numpy()
        base=reference[role]
        check(eligible.sum()==base["n"],"matched support")
        cnt={k:int(v) for k,v in flags.loc[eligible].sum().items()}
        out[role]=dict(calendar=cnt,groups={})
        for k in STRATA:
            sel=eligible&flags[k].to_numpy()
            g,groups=pd.factorize(d.loc[sel,FAM])
            rows={}
            out[role]["groups"][k]=dict(n=int(sel.sum()),families=len(groups),rows=rows)
            if len(groups)<s.MIN_FAMILIES:
                continue
            for name,(axes,y) in values.items():
                x,plus,m=zscore(clipped(axes[sel])).T
                q=orthogonal(np.column_stack([hold[sel],plus]))
                res=many(q,x,m,zscore(clipped(y[sel])),g)
                if k=="all":
                    prior=base["rows"][name+"/basic/matched"]["ab"]
                    check(np.allclose(res["ab"],prior,rtol=1.e-8,atol=1.e-8),"matched replay")
                rows[name]={key:res[key].tolist() for key in ("ab","b","joint","total","direct")}
                rows[name]["a"]=float(res["a"])
    tests=[]
    for k in STRATA[1:]:
        for name in c.BOUNDS:
            pair=[u["groups"][k]["rows"].get(name) for u in out.values()]
            if None in pair:
                continue
            for j,tag in enumerate(["lipid","cgm"]):
                p=max(t["joint"][j] for t in pair) if all(min(t["a"],t["b"][j])>0 for t in pair) else 1.
                tests.append(dict(subset=k,label=name,outcome=tag,p=p))
    family=(len(STRATA)-1)*len(c.BOUNDS)*2
    for r,h in zip(tests,adjusted([z["p"] for z in tests],size=family),strict=True):
        r["holm"]=float(h)
    return dict(results=out,replication=tests,family=family)


def routine(t,d,values,reps=19999):
    """Keep the paired analyte windows from time_panel and a common discovery model."""
    ix=d.index.get_indexer(t.index)
    check(ix.min()>=0 and t.index.is_unique and d.index.is_unique and
          t.role.isin(s.EVAL).all() and t.groupby(FAM).role.nunique().max()==1 and
          np.array_equal(t[FAM].to_numpy(),d[FAM].to_numpy()[ix]),"routine alignment")
    check(t["last"].lt(t.gut_date).all() and t.past_lag.between(1,730).all()
          and t.future_lag.between(90,1095).all(),"paired timing")
    g,groups=pd.factorize(t[FAM])
    check(len(groups)>=s.MIN_FAMILIES,"routine sample")
    cov=np.column_stack([confounders(t,np.ones(len(t),bool)),t.holdout])
    estimates,deriv={},[]
    for name,(axes,_) in values.items():
        x,plus,m=zscore(clipped(axes[ix])).T
        cc=np.column_stack([cov,plus])
        for lab in ANALYTES:
            y,scale=tp.clocks(t,lab)
            result=tp.fit(cc,x,m,y,g,scale)
            for stage,(point,u,p) in zip(tp.STAGES,result,strict=True):
                if stage in STAGES:
                    estimates["/".join((name,lab,stage))]=dict(a=float(point[0]),b=float(point[1]),
                        ab=float(point[2]),p=p)
                    deriv.append(u)
    inf=grouped(np.column_stack(deriv),g,len(groups))*np.sqrt(len(groups)/(len(groups)-1))
    sd,crit=tp.a.intervals(inf,SEED,reps=reps,quantile=.95)
    h=adjusted([v["p"] for v in estimates.values()])
    for v,z,k in zip(estimates.values(),sd,h,strict=True):
        v.update(holm=float(k),ci=[float(v["ab"]+i*1.96*z) for i in (-1,1)],
                 simultaneous=[float(v["ab"]+i*crit*z) for i in (-1,1)])
    return dict(n=len(t),families=len(groups),records=estimates,critical=crit)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=c.OUT/"estimates.json"
    ref=s.get(parent)
    check(ref["code"]==sha(Path(c.__file__)) and s.check_dirs()==s.get(s.SAVETO/"checks.json")["code"]
          and s.get(tp.OUT/"estimates.json")["code"]==sha(Path(tp.__file__)),"version")
    data=s.joined()
    d=data.loc[data.role.isin(s.EVAL)]
    scores=projections(cb.prepare(),d)
    serum=read(raw("lipid"),KEY+["collection_date"],d)
    serum=serum.loc[serum.cohort.eq("10k")]
    base=serum.loc[serum.research_stage.eq("00_00_visit")]
    day=date(base.set_index(PID,verify_integrity=True).collection_date).reindex(d.index)
    lag=(date(serum.collection_date)-serum[PID].map(d.gut_date)).dt.days
    later=lag.between(90,1095)&serum[PID].map(d["last"].lt(d.gut_date))
    matched=timed(d,day,scores,ref["results"])
    matched["any_visit_future"]=int(serum.loc[later,PID].nunique())
    for role,u in matched["results"].items():
        print("CLOCK",role,u["calendar"])
        for label,sub in u["groups"].items():
            for name,v in sub["rows"].items():
                print(role,label,sub["n"],name,"ab",np.round(v["ab"],5),
                      "total",np.round(v["total"],5),"direct",np.round(v["direct"],5))
    for row in matched["replication"]:
        print("REPEAT",row["subset"],row["label"],row["outcome"],"%.6g"%row["holm"])
    t,_=tp.data()
    labs=routine(t,d,scores[0])
    print("ROUTINE",labs["n"],labs["families"],labs["critical"])
    for label,z in labs["records"].items():
        print("%-24s %+.5f [%+.5f,%+.5f] joint[%+.5f,%+.5f] H%.5g"%
              (label,z["ab"],*z["ci"],*z["simultaneous"],z["holm"]))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),bootstrap_source=sha(Path(cb.__file__)),
                    time_source=sha(Path(tp.__file__)),seed=SEED,matched=matched,routine=labs))
    print("CONTRAST TIME VERIFIED",sha(dest))


if __name__=="__main__":
    main()
