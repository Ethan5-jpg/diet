"""Distinguish prior change, newly reported change and observed intake differences."""
import pe_core as p
import pe_longitudinal as ln
import pe_stats as st
from inventory import check
import numpy as np

TARGETS=("fiber","fiber_veg","fiber_plant4","fiber_bread","upf")
SECONDARY=("kcal","grams","protein","carb")


def flags(t,q,later):
    valid,pre,d=ln.history(t,q)
    reported=later[p.co.STABLE]
    in_time=later.question.gt(t.gut_date)&later.question.lt(t.r_gut_date)
    observed=valid&reported.isin([0,1,2]).to_numpy()
    yes=reported.isin([1,2]).to_numpy()
    return dict(prior=valid,before=pre,other=valid&q[p.co.STABLE].ne(1).to_numpy(bool),
       illness=valid&q[p.co.STABLE].ne(2).to_numpy(bool),repeat=observed,
       ordered_repeat=observed&in_time.to_numpy(),new=observed&(d==0)),d,yes.astype(float)


def compare(pre,post,d,c,g):
    rows={}
    tests=[]
    for k in TARGETS+SECONDARY:
        x=pre[k].to_numpy(float)
        y=post[k].to_numpy(float)
        change=y-x
        row={}
        for j,tag in enumerate(("no","yes")):
            ok=d==j
            a,b=x[ok],y[ok]
            row[tag]=dict(mean=[float(a.mean()),float(b.mean())],increase=float((b>a).mean()),
                          decline=float((b<a).mean()),median=float(np.median(b-a)),
                          magnitude=float(np.mean(abs(b-a))),paired=ln.intercept(b-a,p.groups(g[ok])))
        for name,u in (("level",x),("change",change),("absolute",abs(change)),("frequency",(y>x).astype(float))):
            if u.std()<1.e-7:
                continue
            z=st.test(c,d,u,g)[0]
            row[name]=z
            tests.append(z)
        rows[k]=row
    p.st.correct(tests,"holm",size=4*len(rows))
    return rows


def main():
    p.prepare()
    p.result("pe_longitudinal")
    t,q,g,c,dy=ln.paired()
    pre,post=ln.tables(t)
    later=p.co.survey(t,p.co.AWAY)
    groups,d,second=flags(t,q,later)
    info={}
    for k,sel in groups.items():
        h=second if k in ("repeat","ordered_repeat","new") else d
        count=[p.count(sel&(h==j)) for j in (0,1)]
        print("COVERAGE",k,count,flush=True)
        info[k]=dict(n=count)
        if min(np.sum(sel&(h==i)) for i in (0,1))<15:
            continue
        host=np.c_[np.ones(len(t)),t.age_calendar_years,t.sex_code,t.r_gap,
                   t.season1,t.season2,t.days,t.r_days]
        if k in ("repeat","ordered_repeat"):
            host=np.c_[host,d]
        r=compare(pre.loc[sel],post.loc[sel],h[sel],host[sel],p.groups(g[sel]))
        info[k]["rows"]=r
        for tag,u in r.items():
            if tag in TARGETS or k=="prior":
                a,b=u["no"],u["yes"]
                print(k,tag,p.nums(*a["mean"],*b["mean"],a["increase"],b["increase"],
                  a["magnitude"],b["magnitude"],u["level"]["p"],u["change"]["beta"],
                  u["change"]["p"],u["absolute"]["p"],u["frequency"]["p"]))
    p.write(__file__,info,["pe_longitudinal"])


if __name__=="__main__":
    main()
