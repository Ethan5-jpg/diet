"""Food groups explicitly named in the Vegetables category of the diary.

Aggregate nutrients belong to whole logged products, not isolated ingredients.
A multi-group name is counted once in the mixed group. Report group means
only with at least ten consumers per displayed history-by-wave cell.
"""
import pe_core as p
import pe_stats as st
import pe_preparation as prep
import pe_records as rec
import pe_expanded as ex
import pe_longitudinal as ln
import numpy as np
import pandas as pd
from inventory import check,PID,DAY,FAM

PATTERNS={
 "tomato":r"tomato(?:es)?",
 "cucumber":r"cucumbers?",
 "pepper":r"peppers?|capsicums?",
 "roots":r"carrots?|beets?|beetroots?|turnips?|radishes?|radish|parsnips?",
 "brassica":r"cabbages?|broccoli|cauliflower|kale|brussels? sprouts?",
 "greens":r"lettuce|spinach|arugula|rocket|chard|parsley|celery|cilantro|herbs?",
 "allium":r"onions?|garlic|leeks?|scallions?",
 "squash":r"eggplants?|aubergines?|zucchinis?|courgettes?|squash|pumpkins?",
 "peas_beans":r"peas?|beans?|edamame|chickpeas?|lentils?",
 "mushroom":r"mushrooms?",
 "potato":r"potato(?:es)?|french fries",
}
CLASSES=(*PATTERNS,"mixed","other")


def group(a):
    s=a.product_name.astype("string").fillna("")
    label=s.where(s.str.strip().ne(""),a.short_food_name).astype("string").fillna("")
    val=label.str.lower().str.normalize("NFKD").str.replace(r"[\u0300-\u036f]","",regex=True)
    found=np.column_stack([val.str.contains(r"\b(?:"+pat+r")\b",regex=True).to_numpy(bool)
                           for pat in PATTERNS.values()])
    return np.where(found.sum(1)==0,"other",np.where(found.sum(1)>1,"mixed",
                    np.asarray(list(PATTERNS))[np.argmax(found,axis=1)]))


def totals(days,a):
    a=a.reset_index(drop=True)
    labels=pd.Series(group(a),index=a.index,name="group")
    method=prep.tag(a,"full")
    d=days.set_index(DAY)
    def sum_by(where,x):
        df=a.loc[where]
        mat=df.groupby(DAY+[labels.loc[df.index]])[x].sum().unstack(fill_value=0.)
        mat=mat.reindex(index=d.index,columns=CLASSES,fill_value=0.)
        if x=="fiber":
            mat=mat.div(d.energy_kcal,axis=0)*1000.
        return mat.groupby(level=PID).mean()
    res=dict(total=sum_by(np.ones(len(a),bool),"fiber"),
             unknown=sum_by(method=="unknown","fiber"),hot=sum_by(method=="hot","weight_g"))
    orig=prep.table(days,a)[0]
    for k,c in (("total","all_fiber"),("unknown","unknown_fiber"),("hot","hot_weight")):
        paired=orig[c].notna()
        check(np.allclose(orig.loc[paired,c],res[k].loc[paired].sum(1)),"food totals")
    return res


def waves(t,q,stages):
    out=[]
    for stage in stages:
        tables=[]
        for i in range(0,len(t),440):
            u=t.iloc[i:i+440]
            a=q.loc[q.research_stage.eq(stage)&q[PID].isin(u.index)]
            tables.append(totals(a,prep.events(u,a)))
        out.append({k:pd.concat([a[k] for a in tables]).reindex(t.index) for k in tables[0]})
    return out


def history():
    h,q0,q1,p0,p1=ex.pool()
    use=ex.subsets(q0,q1,p0,p1)["past"]
    t=h.loc[use].copy()
    t["gut_date"]=pd.NaT
    start,end=waves(t,rec.da.daily(t),[p.co.FIRST,p.co.AWAY])
    d=q0.loc[use,p.co.STABLE].ne(0).to_numpy(float)
    g=p.groups(t[FAM])
    year=(p0.loc[use,"first"]-pd.Timestamp("2019-01-01")).dt.days/365.25
    gap=(p1.loc[use,"first"]-p0.loc[use,"first"]).dt.days/365.25
    c=np.c_[np.ones(len(t)),t.age_calendar_years,t.sex_code,year,np.cos(year*2*np.pi),
            np.sin(year*2*np.pi),gap,p0.loc[use,"days"],p1.loc[use,"days"]]
    out={}
    tests=[]
    for k in CLASSES:
        a=start["total"][k].to_numpy(float)
        b=end["total"][k].to_numpy(float)
        if min(((x>0)&(d==i)).sum() for x in (a,b) for i in (0,1))<10:
            continue
        info=dict(no=[float(w[d==0].mean()) for w in (a,b)],yes=[float(w[d==1].mean()) for w in (a,b)])
        for tag,y in (("first",a),("last",b),("change",b-a)):
            info[tag]=st.test(c,d,y,g)[0]
            tests.append(info[tag])
        out[k]=info
    p.st.correct(tests,"holm")
    return out


def pe(r):
    q=rec.da.daily(r.t)
    ix=rec.summaries(r.t,q).density.notna().to_numpy()
    t=r.t.loc[ix]
    table,=waves(t,q,[p.co.AWAY])
    d=r.d[ix]
    z=p.io.dosage(r.a.raw[r.sel,3][ix])
    y=p.scaled(r.y[ix])
    g=p.groups(r.g[ix])
    out={}
    tests=[]
    for category in ("total","hot"):
        mat=table[category].to_numpy(float)
        total=mat.sum(1)
        for name,x in zip(("none",*CLASSES),[np.zeros(len(d)),*mat.T],strict=True):
            if name!="none" and (x>0).sum()<10:
                continue
            w=total-x
            good=min(((w>0)&(d==j)).sum() for j in (0,1))
            if good<10:
                continue
            q=st.single(r.c[ix],p.io.dosage(w),d,z,y[:,1]-y[:,0],g)[0]["gap"]
            item=dict(omit=q,fraction=float(x.sum()/total.sum()))
            if name!="none" and min(((x>0)&(d==j)).sum() for j in (0,1))>=10:
                item.update(no=float(x[d==0].mean()),yes=float(x[d==1].mean()),
                            difference=st.test(r.c[ix],d,x,g)[0])
                tests.append(item["difference"])
            out[category+"."+name]=item
    p.st.correct(tests,"holm")
    return out


def tracking():
    t,q,g,c,dy=ln.paired()
    pre,post=waves(t,rec.da.daily(t),[p.co.FIRST,p.co.AWAY])
    tests=[]
    out={}
    for tag in ("total","unknown"):
        z=post[tag]-pre[tag]
        total=z.sum(1).to_numpy(float)
        for key,x in zip(("none",*CLASSES),[np.zeros(len(t)),*z.to_numpy(float).T],strict=True):
            if key!="none" and ((x!=0).sum()<15 or p.clipped(x).std()<1.e-10):
                continue
            item=dict(omit=st.test(c,p.io.dosage(total-x),dy[:,4],g)[0])
            if key!="none":
                item["individual"]=st.test(c,p.io.dosage(x),dy[:,4],g)[0]
                tests.append(item["individual"])
            out[tag+"."+key]=item
    p.st.correct(tests,"holm")
    return out


def main():
    p.prepare()
    ref=p.result("pe_item_tracking")["slopes"]
    m=p.result("pe_hot")
    a=pe(p.cohort())
    check(np.isclose(a["hot.none"]["omit"]["beta"],m["checks"]["main.change"]["ordinary"]["beta"]),"hot")
    for k,r in a.items():
        h=r.get("difference")
        print("PE",k,p.nums(r["fraction"],r["omit"]["beta"]),
            p.nums(r["no"],r["yes"],h["p"],h["holm"]) if h else "",flush=True)
    b=history()
    for k,r in b.items():
        print("FOOD",k,p.nums(*r["no"],*r["yes"]),*[p.nums(r[j]["beta"],r[j]["p"],r[j]["holm"])
                  for j in ("first","last","change")],flush=True)
    h=tracking()
    for k,v in h.items():
        u=v.get("individual")
        print("B",k,p.nums(v["omit"]["beta"]),p.nums(u["beta"],u["p"],u["holm"]) if u else "")
    for name,k in (("total","all_fiber"),("unknown","unknown_fiber")):
        check(np.isclose(h[name+".none"]["omit"]["beta"],ref[k+".adolescentis"]["beta"]),"tracked")
    p.write(__file__,dict(pe=a,history=b,tracking=h),["pe_item_tracking","pe_hot"])


if __name__=="__main__":
    main()
