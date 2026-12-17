"""Test persistence of early diet scores with two real diaries and two stools.

No serum families or survey-to-diary training families enter this check.
All future-adjusted regressions are labeled as such. Use baseline controls
plus follow-up time for forward prediction. Only change and recent models
use post-baseline diary characteristics.
"""
import gbase as g
import gsplit as s
import gcohort as h
import glabels as l
import gproxy as z
import gserum as a
import grain_measured as m
import gresample as r
from gbase import p,PID,check
import numpy as np


def before(t,days,q,date):
    start=days.groupby(PID).date.min().reindex(t.index)
    return (q.question.lt(start)&(date-q.question).dt.days.between(1,365)&
            ~q.repeat_form&(q.nfood>=p.co.MIN_FOODS)).to_numpy(bool)


def fit(c,x,y,gid):
    if len(x)<60 or np.count_nonzero(x)<30 or p.clipped(x).std()<1.e-8:
        return
    w=p.io.dosage(x)
    out={}
    for j,k in enumerate(g.SPECIES):
        b,d,_=r.delete(c,w[:,None],y[:,j],p.groups(gid))
        out[k]=p.st.interval(b[0],d[:,0])
    return out


def crosswalk(x,u,v):
    cor=lambda a,b:float(np.corrcoef(a,b)[0,1])
    return dict(early=cor(x,u),late=cor(x,v),retest=cor(u,v),
                mean0=float(u.mean()),mean1=float(v.mean()),n=len(x))


def main():
    g.prepare()
    old=g.result("grain_measured")
    prior=g.result("grain_change")
    donor,qs,_,_,obs=z.donor()
    t,gid,c,(d0,d1),(m0,m1),_,_=s.two_visits()
    check(len(t)==prior["n"] and len(donor)==old["cross"]["allbread"]["n"],"panel sizes")
    q0,q1=p.co.survey(t),p.co.survey(t,p.co.AWAY)
    valid=before(t,d0,q0,t.gut_date)
    late=before(t,d1,q1,t.r_gut_date)&q1.question.gt(t.gut_date).to_numpy()
    keep=valid&late
    check(valid.sum()>=100,"baseline survey support")
    keys=list(m.SOURCES)
    src=z.features(qs)
    train=obs[keys].to_numpy(float)
    surv=z.predict(src,train,z.features(q0))
    second=z.predict(src,train,z.features(q1)) if keep.sum()>=60 else None
    first,follow=[h.survey_sources(t,d,h.load(t,d))[keys].to_numpy(float) for d in (d0,d1)]
    gap=(t.r_gut_date-t.gut_date).dt.days.to_numpy(float)
    design=l.design(t,d0,t.gut_date)
    oldm,newm,delta=map(p.io.dosage,(m0,m1,m1-m0))
    forward=np.c_[design,gap/365.25]
    base=np.c_[forward,oldm]
    early=np.ones(len(t),bool)
    n=dict(all=len(t),valid=g.count(valid),late=g.count(late),both=g.count(keep),
           family=int(p.groups(gid[valid]).max()+1),gap=np.quantile(gap[valid],[.25,.5,.75]).tolist())
    print("TIME",n,flush=True)
    out={}
    for j,key in enumerate(keys):
        x=surv[:,j]
        u=first[:,j]
        v=follow[:,j]
        diag=crosswalk(x[valid],u[valid],v[valid])
        plans=[("survey_first",valid,design,x,oldm),("diary_first",valid,design,u,oldm),
               ("survey_later",valid,forward,x,newm),("diary_later",valid,forward,u,newm),
               ("survey_future",valid,base,x,newm),("diary_future",valid,base,u,newm),
               ("diary_full",early,base,u,newm),("later_recent",early,np.c_[c,u,oldm],v,newm),
               ("diary_change",early,c,v-u,delta),("lead",early,np.c_[forward,u],v,oldm)]
        if second is not None:
            x1=second[:,j]
            diag["repeat"]=crosswalk(x1[keep],u[keep],v[keep])
            if min((v-u)[keep].std(),(x1-x)[keep].std())>0:
                diag["change_r"]=float(np.corrcoef((x1-x)[keep],(v-u)[keep])[0,1])
            plans.extend([("survey_change",keep,c,x1-x,delta),("same_diary_change",keep,c,v-u,delta)])
        rows={}
        for tag,mask,ctl,food,marker in plans:
            ans=fit(ctl[mask],food[mask],marker[mask],gid[mask])
            if ans:
                rows[tag]=ans
        out[key]=dict(diag=diag,rows=rows)
    allrows=[v for w in out.values() for obj in w["rows"].values() for v in obj.values()]
    print("SLOTS",a.correct(allrows,len(keys)*len(plans)*2))
    for key,u in out.items():
        d=u["diag"]
        print("TRACK",key,g.show(d["early"],d["late"],d["retest"],d.get("change_r",0)))
        for tag,v in u["rows"].items():
            if min(q["p"] for q in v.values())<.05 or tag in ("survey_future","diary_future","diary_change"):
                print("GUT",key,tag,*[g.show(w["beta"],w["p"],w["holm"]) for w in v.values()])
    g.write(__file__,dict(timing=n,rows=out),["grain_measured","grain_change"])


if __name__=="__main__":
    main()
