"""Independent history validation with actual diet changes and two stools.

Validate the exposure side of the PE analysis. No PE values in this sample
are substituted for missing longitudinal outcomes in the PE evaluation set.
"""
import pe_core as p
import pe_records as rec
import pe_sources as src
import pe_stats as st
import serum_shared_score as sh
import numpy as np
import pandas as pd
from inventory import check,FAM,PID
from scores import confounders,train_score,apply_score

COMP=("fiber_veg","fiber_fruit","fiber_nuts","fiber_pulse","fiber_whole","fiber_bread",
      "fiber_plant4","kcal_red_processed","kcal_fish","kcal_dairy")
BASE=("fiber","kcal","upf","carb","protein","sodium")


def paired():
    panel,_,_,parts=p.pa.sf.locked()
    d,q,tr,ev,_,family,taxa,_,_,fit=parts
    allowed=d.r_ordered.eq(True)&~p.co.excluded(d,panel,family)
    t=sh.track.rpt.visits(d.loc[allowed].copy()).dropna(subset=sh.ch.EXTRA)
    g,labels=pd.factorize(family.loc[t.index])
    check(len(t)==690 and len(labels)==659 and not set(panel[FAM])&set(labels),"independent sample")
    ab,names=p.io.s.abundance(d)
    check(taxa==names,"taxonomy")
    pre=ab[d.index.get_indexer(t.index)]
    post=sh.track.second(t,taxa)
    use=fit&~p.co.excluded(d,t,family)
    train=d.loc[use]
    check(not set(family.loc[train.index])&set(labels),"independent training")
    score=train_score(ab[use],train.fiber.to_numpy(float),confounders(train,np.ones(len(train),bool)))
    scores=[]
    for mat in [pre,post]:
        a=p.io.gut_axes(mat,taxa,apply_score(mat,score))
        scores.append(np.c_[a,np.log1p(mat[:,p.panel_indices(taxa)]/.0001)])
    delta=p.io.dosage(scores[1]-scores[0])
    shift=np.c_[t[sh.track.SHIFT],t.role.eq("reserved"),t.role.eq("outside"),
                (t.gut_date-t["last"]).dt.days/30,(t.r_gut_date-t.r_last).dt.days/30]
    c=np.c_[confounders(t,np.ones(len(t),bool)),shift,p.clipped(t[sh.ch.EXTRA].to_numpy(float))]
    x=p.io.dosage((t.r_fiber-t.fiber).to_numpy(float))
    test=st.test(c,x,delta[:,0],g)[0]
    check(np.isclose(test["beta"],.171271,atol=1.e-5),"diary coefficient")
    return t,q.loc[t.index],g,c,delta


def tables(t):
    q=rec.da.daily(t)
    event=rec.events(t,q)
    both=[]
    for stage,prefix in ((p.co.FIRST,""),(p.co.AWAY,"r_")):
        a=q.loc[q.research_stage.eq(stage)]
        v=event.loc[event.research_stage.eq(stage)]
        parts=src.source_table(t,a,v)
        first=t[[prefix+k for k in BASE]].copy()
        first.columns=list(BASE)
        first["grams"]=a.groupby(PID).fiber_g.mean()
        check(np.allclose(first.fiber,a.groupby(PID).density.mean().reindex(t.index)),
              "same diary windows")
        both.append(first.join(parts[list(COMP)]))
    return both


def history(t,q):
    h=q[p.co.STABLE]
    gap=(t.gut_date-q.question).dt.days
    full=h.isin([0,1,2])&gap.between(1,365)
    early=full&q.question.lt(t["first"])
    return full.to_numpy(),early.to_numpy(),h.ne(0).to_numpy(float)


def change(pre,post,c,d,g):
    a={}
    tests=[]
    for name in pre.columns:
        row={}
        v=pre[name].to_numpy(float)
        y=post[name].to_numpy(float)
        check(np.isfinite([v,y]).all(),"paired days")
        for label,m in (("first",v),("last",y),("change",y-v)):
            row[label]=st.test(c,d,m,g)[0]
        row["conditional"]=st.test(np.c_[c,v],d,y,g)[0]
        tests.extend(row.values())
        for k in ("stable","changed"):
            ix=d==int(k=="changed")
            row[k]=[float(w[ix].mean()) for w in (v,y,y-v)]
            row[k+"_paired"]=intercept((y-v)[ix],p.groups(g[ix]))
        a[name]=row
    p.st.correct(tests,"holm")
    p.st.correct([v[k+"_paired"] for v in a.values() for k in ("stable","changed")],"holm")
    return a


def intercept(x,g):
    # Intercept-only family sandwich.
    m=float(x.mean())
    n=int(g.max())+1
    u=np.bincount(g,weights=x-m)/len(x)*np.sqrt(n/(n-1))
    return p.st.interval(m,u)


def regress(t,q,g,c,dy,tables):
    pre,post=tables
    ok,early,d=history(t,q)
    axes=("score","shannon","triad",*p.LABELS)
    rows={}
    tests=[]
    for f in ("fiber","fiber_veg","fiber_plant4","fiber_whole","fiber_nuts","fiber_pulse"):
        x=p.io.dosage((post[f]-pre[f]).to_numpy(float))
        for k,target in zip(axes,dy.T,strict=True):
            allrow=st.test(c,x,target,g)[0]
            v=p.groups(g[ok])
            product=p.st.product(c[ok],x[ok],d[ok],target[ok],v)
            a,u,*_=p.st.fit(np.c_[c[ok],d[ok]],np.c_[x[ok],x[ok]*d[ok]],target[ok],v)
            check(np.isclose(product["beta"],a[1]),"history term")
            key=f+"."+k
            rows[key]=dict(overall=allrow,history=product,stable=p.st.interval(a[0],u[:,0]),
                           changed=p.st.interval(a.sum(),u.sum(1)))
            tests.extend([allrow,product])
    p.st.correct(tests,"holm")
    return rows


def main():
    p.prepare()
    p.result("pe_records")
    t,q,g,c,dy=paired()
    pre,post=tables(t)
    allow,early,d=history(t,q)
    data={}
    print("PAIR",len(t),int(g.max()+1),flush=True)
    for tag,mask in (("question_before_stool",allow),("question_before_diary",early),
                     ("without_illness",allow&q[p.co.STABLE].ne(1).to_numpy(bool))):
        groups=p.groups(g[mask])
        count=np.bincount(d[mask].astype(int))
        print("GROUPS",tag,*count,len(np.unique(groups)),flush=True)
        if count.min()<25:
            continue
        a=t.loc[mask]
        host=np.c_[np.ones(len(a)),a.age_calendar_years,a.sex_code,a.r_gap,
                   a.season1,a.season2,a.days,a.r_days]
        res=change(pre.loc[mask],post.loc[mask],host,d[mask],groups)
        data[tag]=dict(n=count.tolist(),nf=int(groups.max()+1),result=res)
        for name,h in res.items():
            if tag=="question_before_stool" or name in ("fiber","fiber_veg"):
                u=h["change"]
                print(tag[:3],name,p.nums(*h["stable"],*h["changed"],u["beta"],*u["ci"],u["p"],u["holm"],
                       h["conditional"]["beta"],h["conditional"]["p"],h["changed_paired"]["p"],
                       h["changed_paired"]["holm"]))
    out=regress(t,q,g,c,dy,(pre,post))
    for key,v in out.items():
        print("TRACK",key,p.nums(v["overall"]["beta"],v["overall"]["p"],v["overall"]["holm"],
               v["stable"]["beta"],v["changed"]["beta"],v["history"]["beta"],v["history"]["p"],v["history"]["holm"]))
    p.write(__file__,dict(history=data,track=out),["pe_records"])


if __name__=="__main__":
    main()
