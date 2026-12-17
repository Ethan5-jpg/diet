"""Can two diet questionnaires predict a *change* in measured fiber?

Train on repeated diaries in families separate from the DXA trajectory.
Derive a repeated-level score and a score fitted directly to the paired
change. Use plant variables alone and the expanded questionnaire. Validate
against held-out diaries, separately for change and change x triad. Only
the questionnaire responses collected before the scan enter the DXA fit.
Later diaries are validation labels, never DXA inputs.
"""
import study_io as io
import panels as pa
import trajectory as tj
import after_stool as a
import serum_exposure as ex
import serum_cohort as co
import serum_foods as sf
import interaction_stats as st
import day_audit as day
import pandas as pd
import numpy as np
from inventory import FAM,KEY,PID,read,date,check
from schedule_check import count


def extra(t,stage,q):
    cols=["diet_"+k+"_intake" for k in sf.FREQUENCY]+["diet_"+k for k in sf.CATEGORIES]
    cols.extend(v for k in sf.DRINKS for v in co.fields(k))
    col="diet_vegetarian_indicator"
    name="diet_vegeterian_indicator"
    cols=[name if k==col else k for k in cols]
    data=read(co.FORM,KEY+["collection_date"]+cols,t).rename(columns={name:col})
    u=data.loc[data.cohort.eq("10k")&data.research_stage.eq(stage)]
    x=u.loc[~u.duplicated(PID,keep=False)].set_index(PID).reindex(t.index)
    check(date(x.collection_date).eq(q.question).all(),"extended dates")
    return sf.encode(x).to_numpy(float)


def learners(train,label,test):
    # Array has people, two visits, then features. Winsorization and
    # imputation are learned only in the training families.
    p=train.shape[-1]
    keep=np.isfinite(train).any(axis=(0,1))
    f=lambda m:m.reshape(-1,p)[:,keep]
    fit=ex.learn(f(train),label.ravel(),"diet")
    def transform(x):
        return ex.transform(f(x),fit["scale"]).reshape(len(x),2,-1)
    z=transform(train)
    w=transform(test)
    levels=w@np.asarray(fit["weights"])+fit["intercept"]
    delta=sf.model(z[:,1]-z[:,0],label[:,1]-label[:,0],w[:,1]-w[:,0])[0]
    return levels,delta


def agreement(x,y,groups):
    sel=np.isfinite(y)&np.isfinite(x)
    g,fam=pd.factorize(groups[sel])
    if len(fam)<20:
        return dict(n=count(sel))
    u=x[sel]
    v=y[sel]
    if min(u.std(),v.std())<1.e-9:
        return dict(n=len(g),nf=len(fam),constant=True)
    b,r,*_=st.fit(np.ones((len(g),1)),u[:,None],v,g)
    return dict(n=len(g),nf=len(fam),r=float(np.corrcoef(u,v)[0,1]),slope=st.interval(b[0],r[:,0]),
                r2=float(1.-np.mean((u-v)**2)/v.var()))


def reliability(t):
    x=day.daily(t)
    table=[]
    for stage in (co.FIRST,co.AWAY):
        u=x.loc[x.research_stage.eq(stage)].sort_values("date")
        k=u.groupby(PID).cumcount()%2
        g=u.groupby([PID,k]).density.agg(["size","mean"])
        y=g["mean"].where(g["size"].ge(2)).unstack().reindex(t.index)
        table.append(y.to_numpy(float))
    early,late=table
    delta=late-early
    return {k:agreement(v[:,0],v[:,1],t[FAM].to_numpy()) for k,v in
            (("first",early),("late",late),("change",delta))}


def prepare():
    t,cal,pred,_=tj.roster()
    h,fam=co.family_map()
    q=[co.survey(h,k) for k in (co.FIRST,co.AWAY)]
    diary=[ex.diary(h,k) for k in (co.FIRST,co.AWAY)]
    ok=q[0].question.lt(q[1].question)&diary[0]["last"].lt(diary[1]["first"])
    for u,d in zip(q,diary):
        ok &= u.nfood.ge(co.MIN_FOODS)&~u.repeat_form&(u.question-d["first"]).dt.days.abs().le(365)
    train=h.loc[ok&~fam.isin(fam.loc[t.index])]
    nf=int(fam.loc[train.index].nunique())
    check(not set(fam.loc[t.index])&set(fam.loc[train.index]),"separation")
    frame=pd.concat([train[[PID]],h.loc[t.index,[PID]]])
    q=[u.loc[frame.index] for u in q]
    check(q[0].question.loc[t.index].lt(t.gut_date).all() and t.gut_date.lt(t.q2).all() and
          q[1].question.loc[t.index].eq(t.q2).all() and t.q2.lt(t.y1).all(),"prospective surveys")
    y=np.column_stack([d.loc[train.index,"fiber"].to_numpy(float) for d in diary])
    x=np.stack([ex.predictors(u).to_numpy(float) for u in q],axis=1)
    other=np.stack([extra(frame,k,u) for k,u in zip((co.FIRST,co.AWAY),q)],axis=1)
    diets={"original":(pred["predicted"].mean(1),t.x2.to_numpy(float)-t.x1.to_numpy(float))}
    if nf>=30:
        for k,w in (("plant",x),("extended",np.concatenate([x,other],axis=2))):
            level,delta=learners(w[:len(y)],y,w[len(y):])
            diets[k+"_level"]=(level.mean(1),level[:,1]-level[:,0])
            diets[k+"_change"]=(level.mean(1),delta)
    first=diary[0].loc[t.index]
    valid=first["last"].lt(t.gut_date)&t.fiber2.notna()
    actual=np.c_[first.fiber.where(valid),t.fiber2.where(valid)].astype(float)
    rel=reliability(t.loc[valid])
    meta=dict(n=len(t),training=len(train),nf=nf,reliability=rel,
              before=count(valid&t.end2.lt(t.y1)),after=count(valid&t.start2.gt(t.y1)))
    return t,cal["fat_lean"].loc[t.index],diets,actual,meta


def main():
    io.preflight()
    source=io.result("trajectory")
    v,z,diets,pair,meta=prepare()
    print("PAIR",meta["n"],meta["training"],meta["nf"],"before",meta["before"],"after",meta["after"])
    for key,r in meta["reliability"].items():
        print("RELIABILITY",key,r["n"],r.get("r"))
    true=pair[:,1]-pair[:,0]
    h=io.dosage(v.three.to_numpy(float))
    g=pd.factorize(v[FAM])[0]
    y=pa.f.measures(z,"fat_lean","stool")
    c=np.c_[pa.sf.covariates(v),(v.y1-v.q2).dt.days/30]
    rows={}
    agreement_rows={}
    for name,(avg,delta) in diets.items():
        stats=dict(avg=agreement(avg,pair.mean(1),g),delta=agreement(delta,true,g),
                   product=agreement((delta-delta.mean())*h,(true-np.nanmean(true))*h,g))
        agreement_rows[name]=stats
        print(name,"VALIDATE",stats["delta"]["n"],*[q.get("r") for q in stats.values()])
        x=io.dosage(delta)
        m=io.dosage(avg)
        for phase,resp,cov in (("prior",y[:,0],c),("follow",y[:,1],c),("change",y[:,1]-y[:,0],c),
                               ("conditioned",y[:,1],np.c_[c,y[:,0]])):
            rows[name+"."+phase]=st.product(np.c_[cov,m,m*h],x,h,resp,g,draws=9999)
    check(np.isclose(agreement_rows["original"]["delta"]["r"],source["meta"]["proxy_change"]["r"]),
          "held-out change check")
    hits=int(st.correct(list(rows.values()),"holm"))
    print("HOLM",len(rows),hits)
    for k,r in rows.items():
        print(k,*[round(r[j],6) for j in ("beta","p","score_p","holm")])
    io.save(__file__,dict(meta=meta,agreements=agreement_rows,rows=rows,hits=hits),
            ["panels.py","interaction_stats.py","after_stool.py","day_audit.py","dxa_timing.py",
             "trajectory.py","schedule_check.py"],["trajectory"])


if __name__=="__main__":
    main()
