"""Family-held-out PE tests for food and microbial marker selection.

Hold the PE class fixed. Compare adding one three-way interaction to the same
trained lower-order model. In every training split either fix the exposure
and marker or select from several foods and microbes. Swap the food measure
at prediction time only in the matched sample. The diary follows blood and
therefore cannot serve as a prospective predictor.
"""
from collections import Counter
import pe_core as p
import pe_cooked as ck
import pe_records as rec
import pe_sources as src
import pe_stats as st
import pe_search as ps
import locked_cv as cv
import selected_cv as sc
import numpy as np
import pandas as pd
from inventory import check

PENALTIES=(.05,1.,10.)


def get(r):
    q=rec.da.daily(r.t)
    u=rec.summaries(r.t,q)
    base=src.real(r.t,q,u).reindex(r.t.index)
    a={k:np.log1p(v) for k,v in ck.codes(r.t).items()}
    a["estimate"]=r.t.x_predicted.to_numpy(float)
    b={k:base["fiber_"+k].to_numpy(float) for k in [*src.GROUPS,"plant4"]}
    b["density"]=u.density.to_numpy(float)
    w=r.raw[r.sel]
    z={key:np.log1p(v/.0001) for key,v in zip((*p.LABELS,"triad"),np.c_[w,w.sum(1)].T)}
    c=np.c_[r.c[:,:-3],r.t[p.pa.risk.SIZE].to_numpy(float)]
    check(np.allclose(p.io.dosage(c[:,-3:]),r.c[:,-3:]) or
          np.allclose(p.io.dosage(r.all[p.pa.risk.SIZE].to_numpy(float))[r.sel],r.c[:,-3:]),"host columns")
    pair=r.pairs["pe"][r.sel]
    y=pair[:,1]-pair[:,0]
    return a,b,z,c,y


def select(c,foods,z,d,y,g,tr,anchor):
    items={}
    ranks={}
    for k,v in foods.items():
        if np.isfinite(v[tr]).sum()<20:
            continue
        a=np.where(np.isfinite(v),v,np.nanmedian(v[tr]))
        if np.std(a[tr])<1.e-7 or (k!=anchor and (a[tr]>0).sum()<10):
            continue
        for m,b in z.items():
            u,w=ps.design(c,np.c_[a,b],d,tr)
            ranks[k,m]=ps.rank(u,w,y,tr,g)
            items[k,m]=u,w
    triad=max((k for k in ranks if k[1]=="triad"),key=ranks.get)
    any_pair=max(ranks,key=ranks.get)
    choice={m:(anchor,m) for m in z}
    choice.update(select_food=triad,select_pair=any_pair)
    return {k:items[v] for k,v in choice.items()},choice


def transfer(c,a,b,z,d,tr):
    # Fit each food standardization on the training families only.
    u,w=ps.design(c,np.c_[a,z],d,tr)
    v,t=ps.design(c,np.c_[b,z],d,tr)
    train=tr[:,None]
    ab=(np.where(train,u,v),np.where(train,w,t))
    ba=(np.where(train,v,u),np.where(train,t,w))
    return dict(cooked=(u,w),diary=(v,t),to_diary=ab,to_cooked=ba)


def run(c,d,y,g,foods,z,anchor):
    selection={}
    n=len(y)
    losses={}
    for i,seed in enumerate(sc.SEEDS):
        folds=cv.folds(g,seed)
        for j in range(cv.FOLDS):
            tr=folds!=j
            check(not set(g[tr])&set(g[~tr]),"family mixing")
            if anchor is None:
                work=transfer(c,foods[ck.COOK],foods["veg"],z["triad"],d,tr)
            else:
                work,pairs=select(c,foods,z,d,y,g,tr,anchor)
                for key in ("select_food","select_pair"):
                    item=".".join(pairs[key])
                    selection.setdefault(key,Counter())[item]+=1
            for k,(u,w) in work.items():
                for penalty in PENALTIES:
                    tag=k+"."+str(penalty)
                    if tag not in losses:
                        losses[tag]=np.full((len(sc.SEEDS),n,3),np.nan)
                    losses[tag][i,~tr]=ps.compare(u,w,y,tr,penalty)
    rows={}
    for k,v in losses.items():
        check(np.isfinite(v).all(),"test coverage")
        rows[k]=ps.summary(v,g)
    return dict(n=n,nf=int(g.max()+1),selection=selection,rows=rows)


def omnibus(r,panels,z):
    # Same training-independent PE target for each test, correlated scores
    # aligned on the union of households, without single-food imputation.
    tests=[]
    scores=[]
    out={}
    for panel,foods in panels.items():
        for name,a in foods.items():
            good=np.isfinite(a)
            d=r.d[good]
            if min(((a[good]>0)&(d==i)).sum() for i in (0,1))<10:
                continue
            g,fam=pd.factorize(r.g[good])
            x=p.io.dosage(a[good])
            y=p.scaled(r.y[good])
            for k in ("change","conditioned"):
                c=p.precov(r.c[good],d,y,k)
                for marker,b in z.items():
                    m=p.io.dosage(b[good])
                    row,_,s=st.single(c,x,d,m,p.series(y)[k],g)
                    v=row["gap"]
                    v["n"]=len(d)
                    score=np.zeros(r.nf)
                    score[fam]=s
                    scores.append(score)
                    tests.append(v)
                    out[".".join((panel,name,marker,k))]=v
    st.signs(tests,scores)
    return out


def main():
    p.prepare()
    p.result("pe_sizes")
    p.result("pe_sources")
    r=p.cohort()
    a,b,z,c,y=get(r)
    rows=omnibus(r,dict(form=a,diary=b),z)
    print("GRID",len(rows))
    for k,v in rows.items():
        if v["holm"]<.10 or v["maxp"]<.10 or any(s in k for s in (ck.COOK+".triad","veg.triad","estimate.triad")):
            print("TARGET",k,v["n"],p.nums(v["beta"],v["p"],v["sign"],v["maxp"],v["holm"]))
    fit={}
    for tag,food,k,sample in (("form",a,ck.COOK,a[ck.COOK]),("diary",b,"veg",b["veg"]),
                              ("swap",{ck.COOK:a[ck.COOK],"veg":b["veg"]},None,a[ck.COOK]+b["veg"])):
        use=np.isfinite(sample)
        h={s:u[use] for s,u in food.items()}
        ab={s:u[use] for s,u in z.items()}
        table=run(c[use],r.d[use],y[use],p.groups(r.g[use]),h,ab,k)
        fit[tag]=table
        print("GROUP",tag,table["n"],table["nf"],table["selection"],flush=True)
        for j,u in table["rows"].items():
            print(tag,j,u["wins"],p.nums(u["gain"]["pct"],*u["gain"]["ci"],
                                      u["base_v_mean"]["pct"],u["added_v_mean"]["pct"]))
    p.write(__file__,dict(scan=rows,cv=fit,seeds=sc.SEEDS,folds=cv.FOLDS),["pe_sizes","pe_sources"])


if __name__=="__main__":
    main()
