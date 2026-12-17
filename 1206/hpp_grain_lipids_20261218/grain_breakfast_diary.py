"""Timing checks for the selected PC 34:4 modification.

Contrast earlier blood in unrelated families, paired blood and real diary
fiber near the later draw, then the stool collected after that draw.
Estimate the same early survey score in each matched late subset.
"""
import gbase as g
import gproxy as z
import gassay as u
import gserum as a
import gfocal as f
import grain_breakfast as b
import grain_specificity as spec
import grain_diary_check as day
import grain_prior as early
from gbase import p,PID,KEY,read,raw,date,check
import numpy as np

KEYS=("breakfast","cereal","oats","granola","cereal_other","oats_granola")


def before(q,t,h,c,obs,logs):
    v=p.co.baseline(read(raw("lipid"),KEY+["collection_date",b.LIPID],t))
    v=v.loc[~v.duplicated(PID,keep=False)].set_index(PID).reindex(t.index)
    when=date(v.collection_date)
    y=v[b.LIPID].where(when.lt(t.gut_date)&when.gt(q.question)).to_numpy(float)
    out={}
    for key in KEYS:
        x=obs[key].to_numpy(float)
        out["diary_"+key]=early.analyze(c,h,x,logs,y,False)
    pred=z.cross(q,h,obs[list(KEYS)].to_numpy(float))[0]
    out["proxy_breakfast"]=early.analyze(c,h,pred[:,0],logs,y,False)
    for key in b.ACTUAL:
        out[key]=early.analyze(c,h,a.reports(q)[key].to_numpy(float),logs,y,key in a.CHOICES)
    return {k:v for k,v in out.items() if v is not None}


def plans(v,sample,q,values):
    idx=v["t"].index.get_indexer(sample.index)
    check((idx>=0).all(),"timing alignment")
    base=np.c_[v["basic"][idx],np.log(q.kcal),q.days,(q.start-sample.y1).dt.days]
    dates=spec.season(sample)
    cover=np.isfinite(np.stack([x[idx] for k,x in values.items() if k!=b.LIPID],axis=2)).sum(2)
    return idx,{"basic":base,"expanded":np.c_[base,dates,cover]}


def main():
    g.prepare()
    old=g.result("grain_breakfast")
    ref=g.result("grain_validate")
    t,q,h,c,obs=z.donor()
    v=a.inputs()
    ab,idx=p.pa.sf.stool(t,v["taxa"])
    check(idx.equals(t.index) and not set(t[g.FAM])&set(v["family"]),"independent households")
    comparison=before(q,t,h,c,obs,g.logeb(ab,v["taxa"]))
    tests=[w["interaction"][k] for w in comparison.values() for k in g.SPECIES]
    print("PRIOR",a.correct(tests))
    for name,w in comparison.items():
        print("PRE",name,w["n"],*[g.show(w["interaction"][k]["beta"],w["interaction"][k]["p"])
                                for k in g.SPECIES])
    val,_=u.stored(v,u.fields())
    check(len(v["t"])==old["tests"][b.MAIN]["base"]["n"],"PC pairs")
    sample,foods,info=z.cohort_late(v)
    check(info==ref["timing"],"late group")
    diary=g.rec.summaries(sample,g.rec.da.daily(sample))
    pos,ctls=plans(v,sample,diary,val)
    pred=z.predict(z.features(q),obs[list(KEYS)].to_numpy(float),z.features(sample))
    post=f.late(v)[pos]
    post[~diary.end.lt(sample.gut2_date).to_numpy()]=np.nan
    y=val[b.LIPID][pos]
    out={}
    for j,key in enumerate(KEYS):
        src=foods[key].to_numpy(float)
        for label,c0 in ctls.items():
            for tag,m in [("initial",v["logs"][pos]),("after",post)]:
                row=day.model(c0,v["family"][pos],m,pred[:,j],src,y,True)
                if row is not None:
                    out[key+"|"+label+"|"+tag]=row
    for tag in ("predicted","observed"):
        print("FAMILY",tag,a.correct([w[tag][k] for w in out.values() for k in g.SPECIES],len(KEYS)*8))
    for name,w in out.items():
        print("RECORD",name,w["n"],w["eaters"],g.show(w["r"]),
              *[g.show(w[k]["E"]["beta"],w[k]["E"]["p"],w[k]["E"]["holm"]) for k in ("predicted","observed")],
              g.show(w["observed"]["B"]["beta"],w["observed"]["B"]["p"]))
    g.write(__file__,dict(before=comparison,late=out),["grain_breakfast","grain_validate"])


if __name__=="__main__":
    main()
