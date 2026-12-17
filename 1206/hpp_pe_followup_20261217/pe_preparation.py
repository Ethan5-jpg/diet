"""Use explicit cooking labels within the diary's Vegetables category.

Keep potato, mixed, soup, unmarked and salad/raw tags distinct. A non-match
is not a claim about the item's true preparation. All weights and nutrients
belong to the logged item, including recipes. No food names are exported.
"""
import pe_core as p
import pe_stats as st
import pe_records as rec
import pe_vegetable as veg
import pe_cooked as ck
import numpy as np
import pandas as pd
from inventory import read,date,PID,DAY,check

KIND=("potato","mixed","soup","hot","salad","unknown")
LABELS=("hot","salad","unknown","broad","without","all")
METRICS=("fiber","weight","days")
HOT=r"\b(?:cooked|boiled|grilled|baked|oven|roast(?:ed)?|braised|steamed|stewed|saute(?:ed|d)?|fried|stir[- ]?fry|poached|simmered|broiled|charred)\b"
SALAD=r"\b(?:salads?|raw|uncooked|coleslaw|slaw)\b"
POTATO=r"\b(?:potato(?:es)?|french fries)\b"
SOUP=r"\b(?:soups?|stews?|casseroles?|pies?)\b"


def classify(a):
    z=a.astype("string").fillna("").str.normalize("NFKD").str.replace(
        r"[\u0300-\u036f]","",regex=True).str.lower()
    def contains(pattern):
        return z.str.contains(pattern,regex=True,na=False).to_numpy(bool)
    raw=contains(SALAD)
    hot=contains(HOT)
    soup=contains(SOUP)
    # Keep generic salad and explicit heat labels separate when both occur.
    return np.select((contains(POTATO),raw&(hot|soup),soup,hot,raw),KIND[:-1],default=KIND[-1])


def tag(a,which):
    name=a.product_name.astype("string").fillna("")
    short=a.short_food_name.astype("string").fillna("")
    if which=="full":
        return classify(name.where(name.str.strip().ne(""),short))
    if which=="union":
        return classify(name+" "+short)
    if which=="short":
        return classify(short)
    raise ValueError(which)


def events(t,q):
    fields=DAY+["food_category","short_food_name","product_name","weight_g","qc_primary_eligible",
                "calories_kcal_clean","dietary_fiber_g_clean"]
    raw=read(rec.EVENT,fields,t)
    raw["date"]=date(raw.date)
    a=raw.loc[raw.qc_primary_eligible].merge(q[DAY],on=DAY,validate="many_to_one")
    a=a.rename(columns={"calories_kcal_clean":"kcal","dietary_fiber_g_clean":"fiber"})
    d=q.set_index(DAY)
    totals=a.groupby(DAY)[["kcal","fiber"]].sum().reindex(d.index)
    check(np.allclose(totals,d[["energy_kcal","fiber_g"]]),"matched meal totals")
    return a.loc[a.food_category.astype("string").str.strip().eq("Vegetables")].copy()


def table(q,a,which="full"):
    d=q.set_index(DAY)
    tags=tag(a,which)
    part=pd.Series(tags,index=a.index,name="category")
    valid=a.weight_g.between(0,2400)
    support={}
    values={}
    for key,groups in (("hot",["hot"]),("salad",["salad"]),("unknown",["unknown"]),
               ("broad",["hot","soup"]),("without",["salad","unknown","mixed","soup"]),
               ("all",KIND)):
        sel=part.isin(groups)
        use=a.loc[sel]
        count=use.groupby(DAY).size().reindex(d.index,fill_value=0)
        values[key+"_days"]=count.gt(0).astype(float)
        values[key+"_fiber"]=1000.*use.groupby(DAY).fiber.sum().reindex(d.index,fill_value=0)/d.energy_kcal
        mass=use.groupby(DAY).weight_g.sum().reindex(d.index,fill_value=0).astype(float)
        bad=a.loc[sel&~valid].groupby(DAY).size().reindex(d.index,fill_value=0)
        values[key+"_weight"]=mass.where(bad.eq(0))
    for key in KIND:
        z=part.eq(key)
        n=a.loc[z,PID].nunique()
        support[key]=dict(people=p.count(a.loc[z,PID].drop_duplicates().notna()))
        if n>=10:
            support[key].update(energy_fraction=float(a.loc[z,"kcal"].sum()/a.kcal.sum()),
                     fiber_fraction=float(a.loc[z,"fiber"].sum()/a.fiber.sum()))
    daily=pd.DataFrame(values,index=d.index)
    check((daily.all_fiber<=d.density+1.e-7).all(),"fiber mass")
    group=daily.groupby(level=PID)
    avg=group.mean().where(group.count().eq(group.size(),axis=0))
    return avg,support


def attach(r):
    q=veg.daily(r.t,p.co.AWAY)
    h=veg.means(r.t,q)
    use=h.days.ge(3)
    days=q.loc[q[PID].isin(r.t.index[use])]
    a=events(r.t.loc[use],days)
    out={}
    metadata={}
    for k in ("full","union","short"):
        u,metadata[k]=table(days,a,k)
        check(np.allclose(u.all_fiber,h.loc[u.index,"fiber"]),"vegetable totals")
        out[k]=u.reindex(r.t.index)
    dates=days[PID].map(r.t.y1)
    prior=days.loc[days.date.gt(dates)&(days.date-dates).dt.days.le(90)]
    g=veg.means(r.t,prior)
    clip=prior.loc[prior[PID].isin(r.t.index[g.days.ge(3)])]
    out["after"]=table(clip,events(r.t,clip))[0].reindex(r.t.index)
    return out,metadata


def analyze(r,frames):
    ans={}
    tests=[]
    scores=[]
    compare=[]
    cook=ck.codes(r.t)
    for which,t in frames.items():
        for key in LABELS if which=="full" else ("hot","salad","broad"):
            for metric in METRICS if which in ("full","after") else ("fiber",):
                a=t[key+"_"+metric].to_numpy(float)
                use=np.isfinite(a)
                d=r.d[use]
                w=a[use]
                count=[int(((w>0)&(d==j)).sum()) for j in (0,1)]
                if len(d)<50 or min(count)<10 or w.std()<1.e-9:
                    continue
                g,fam=pd.factorize(r.g[use])
                c=r.c[use]
                x=p.io.dosage(w)
                z=p.io.dosage(r.a.raw[r.sel][use,3])
                y=p.scaled(r.y[use])
                diff=st.test(c,d,w,g)[0]
                compare.append(diff)
                item=dict(n=len(d),positive=int(sum(count)),no=float(w[d==0].mean()),
                        yes=float(w[d==1].mean()),difference=diff)
                for col,code in (("cooked",ck.COOK),("raw",ck.RAW)):
                    v=np.log1p(cook[code][use])
                    sel=np.isfinite(v)
                    if w[sel].std()>1.e-9:
                        item[col]=float(np.corrcoef(p.io.dosage(v[sel]),p.io.dosage(w[sel]))[0,1])
                for clock in ("change","conditioned"):
                    row,_,s=st.single(p.precov(c,d,y,clock),x,d,z,p.series(y)[clock],g)
                    item[clock]=row
                    h=np.zeros(r.nf)
                    h[fam]=s
                    tests.append(row["gap"])
                    scores.append(h)
                ans[".".join((which,key,metric))]=item
    st.signs(tests,scores)
    p.st.correct(compare,"holm")
    return ans


def main():
    p.prepare()
    prior=p.result("pe_vegetable")
    r=p.cohort()
    frames,meta=attach(r)
    print("LABEL",meta["full"],flush=True)
    ans=analyze(r,frames)
    check(np.isclose(ans["full.all.fiber"]["change"]["gap"]["beta"],
                     prior["main"]["change"]["gap"]["beta"]),"exposure identity")
    print("SCOPE",len(ans))
    for k,u in ans.items():
        z=u["change"]["gap"]
        b=u["conditioned"]["gap"]
        print(k,u["n"],u["positive"],p.nums(u["no"],u["yes"],u["difference"]["p"],
            u.get("cooked",0.),u.get("raw",0.),z["beta"],*z["ci"],z["p"],z["maxp"],z["holm"],b["beta"],b["p"]))
    p.write(__file__,dict(meta=meta,rows=ans),["pe_vegetable"])


if __name__=="__main__":
    main()
