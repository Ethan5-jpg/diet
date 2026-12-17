"""Use actually reported late fiber to probe selected proxy interactions.

These diaries can follow the blood draw and are never used as earlier
exposures. Compare the same people on predicted and measured intake.
Use the early stool and, separately, the stool after the blood, if present.
Report the early-blood comparison in disjoint households for ceramide.
"""
import gbase as g
import gassay as u
import gproxy as z
import gserum as a
import gfocal as f
import grain_calibrated as cal
from gbase import p,check,PID,KEY,read,raw,date
import numpy as np

CER="cer_d18:1/c26:0"
FOOD=("allgrain","allbread","bread","wholebread","grain_minus_veg","nonpotato_minus_veg","granola")
CASES={CER:FOOD,"tag_43:1":("granola","cereal","oats_granola"),"tag_60:11":("granola","cereal","oats_granola"),
       "pce_38:5":("allbread","bread"),"pc_40:8":("cereal_other","cereal")}


def model(c,h,m,x,d,y,paired):
    base=np.isfinite(y[:,1])&np.isfinite(m).all(1)&np.isfinite(x)&np.isfinite(d)
    if paired:
        base&=np.isfinite(y[:,0])
    n=base.sum()
    if n<40 or np.count_nonzero(d[base])<10:
        return
    u=p.io.dosage(m[base])
    fam=p.groups(h[base])
    resp=p.zscore(y[base,1])
    q=c[base]
    if paired:
        q=np.c_[q,p.zscore(y[base,0])]
    if n<q.shape[1]+16:
        return
    predicted=p.io.dosage(x[base])
    observed=p.io.dosage(d[base])
    r=float(np.corrcoef(predicted,observed)[0,1])
    return dict(n=int(n),eaters=int((d[base]!=0).sum()),r=r,
           predicted=f.fit(q,predicted,u,fam,resp),observed=f.fit(q,observed,u,fam,resp))


def before(t,q,obs,c,gid,taxa):
    labs=p.co.baseline(read(raw("lipid"),KEY+["collection_date",CER],t))
    v=labs.loc[~labs.duplicated(PID,keep=False)].set_index(PID).reindex(t.index)
    when=date(v.collection_date)
    ab,idx=p.pa.sf.stool(t,taxa)
    check(idx.equals(t.index),"stool alignment")
    logs=g.logeb(ab,taxa)
    y=v[CER].to_numpy(float)
    mask=(q.question.lt(when)&when.lt(t.gut_date)).to_numpy()&np.isfinite(y)
    w=obs[list(FOOD)].copy()
    w["weekly"]=a.reports(q).bread
    rows={}
    for name,z0 in w.items():
        x=z0.to_numpy(float)
        ok=mask&np.isfinite(x)
        if ok.sum()>=100 and (x[ok]!=0).sum()>=30:
            rows[name]=f.fit(c[ok],p.io.dosage(x[ok]),p.io.dosage(logs[ok]),
                                  p.groups(gid[ok]),p.zscore(y[ok]))
    return rows


def main():
    g.prepare()
    g.result("grain_ceramide")
    prev=g.result("grain_validate")
    g.result("grain_actual")
    v=a.inputs()
    t,q,gid,c,obs=z.donor()
    check(not set(t[g.FAM])&set(v["family"]),"holdout")
    cmp=before(t,q,obs,c,gid,v["taxa"])
    for name,fit in cmp.items():
        print("BEFORE",name,fit["n"],g.show(fit["B"]["beta"],fit["B"]["p"],fit["E"]["beta"],fit["E"]["p"]))
    predicted=cal.learn(q,gid,obs,v["t"],prev["info"])
    sample,measured,info=z.cohort_late(v)
    pos=v["t"].index.get_indexer(sample.index)
    check((pos>=0).all() and info==prev["timing"],"matched late diaries")
    day=g.rec.summaries(sample,g.rec.da.daily(sample))
    cov=np.c_[v["basic"][pos],np.log(day.kcal),day.days,(day.start-sample.y1).dt.days]
    outcomes=u.readings(sample,list(CASES))
    post=f.late(v)[pos]
    post[~day.end.lt(sample.gut2_date).to_numpy()]=np.nan
    rows={}
    for lipid,keys in CASES.items():
        for key in keys:
            d=measured[key].to_numpy(float)
            x=predicted["proxy_"+key].to_numpy(float)[pos]
            for stage,m0 in (("initial",v["logs"][pos]),("late",post)):
                for paired in (True,False):
                    w=model(cov,v["family"][pos],m0,x,d,outcomes[lipid],paired)
                    if w is None:
                        continue
                    label="|".join((lipid,key,stage,"paired" if paired else "all"))
                    rows[label]=w
    tests=[w["observed"][k] for w in rows.values() for k in g.SPECIES]
    print("TEST",a.correct(tests,8*sum(map(len,CASES.values()))))
    for key,w in rows.items():
        if "initial" in key or min(w["observed"][k]["p"] for k in g.SPECIES)<.02:
            code="B" if key.startswith(CER) else "E"
            b=w["observed"][code]
            z0=w["predicted"][code]
            print("ACTUAL",key,w["n"],w["eaters"],g.show(w["r"],z0["beta"],z0["p"],b["beta"],
                  *b["ci"],b["p"],b["holm"]))
    g.write(__file__,dict(rows=rows,earlier=cmp,timing=info),["grain_ceramide","grain_validate","grain_actual"])


if __name__=="__main__":
    main()
