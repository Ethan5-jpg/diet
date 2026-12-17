"""What participants reported when they said their diet had changed.

Baseline group comparisons describe levels at the survey, not the unobserved
diet five years earlier. Refit the external diary-to-questionnaire mapping
after removing each food block. Separate nominal tests from grouped tests.
"""
import pe_core as p
import pe_stats as st
import serum_foods as foods
import numpy as np
import pandas as pd
from inventory import check,read,PID,KEY,date

FOOD=p.co.FOODS
EXTRA=["diet_"+k+"_intake" for k in foods.FREQUENCY]


def valid_type(cell):
    v=np.asarray(cell,dtype=float).ravel()
    return v[np.isfinite(v)&(v>0)]


def dietary(t):
    raw=p.co.baseline(read(p.co.FORM,KEY+["collection_date",*EXTRA,"diet_vegeterian_indicator"],t))
    raw=raw.loc[~raw.duplicated(PID,keep=False)].set_index(PID).reindex(t.index)
    check(date(raw.collection_date).eq(t.question).all(),"same survey")
    v=p.co.quantities(t)
    for label,k,j in (("white","bread",1),("wholegrain","bread",3),("oats","cereal",3),
                      ("granola","cereal",4)):
        a=t["diet_"+k+"_type"].map(valid_type)
        # Nonconsumers with known zero intake have no intake of the subtype.
        v[label]=a.map(lambda u:float(j in u) if len(u) else np.nan).mask(v[k].eq(0),0.)
    for label,k in zip(foods.FREQUENCY,EXTRA,strict=True):
        w=raw[k].astype(float)
        v[label]=w.where(w.between(0,5))
    for k in ("vegetarian","weekly"):
        out=raw.diet_vegeterian_indicator if k=="vegetarian" else t[p.co.WEEKLY]
        v[k]=out.where(out.between(*((0,1) if k=="vegetarian" else (1,4)))).astype(float)
    return v


def describe(df,c,d,g):
    out={}
    for k,v in df.items():
        u=v.to_numpy(float)
        good=np.isfinite(u)
        a=u[good&(d==0)]
        b=u[good&(d==1)]
        if min(len(a),len(b))<10 or np.std(u[good])<1.e-10:
            continue
        if set(u[good])<={0.,1.} and min(a.sum(),b.sum(),len(a)-a.sum(),len(b)-b.sum())<10:
            continue
        target=u[good]
        if len(np.unique(target))>=10:
            target=p.clipped(target)
        if np.std(target)<1.e-10:
            continue
        row=st.test(c[good],d[good],target,p.groups(g[good]))[0]
        out[k]=dict(n=[len(a),len(b)],raw=[float(a.mean()),float(b.mean())],
              med=[float(np.median(a)),float(np.median(b))],scaled=row["beta"]/float(target.std(ddof=1)),**row)
    p.st.correct(list(out.values()),"holm",size=len(df.columns))
    return out


def baseline(r):
    v=dietary(r.t)
    v["estimated"]=r.t.x_predicted
    v["bmi"]=r.t.bmi
    age=r.t.age_calendar_years.to_numpy(float)
    c=np.c_[np.ones(len(age)),(age-50)/10.,r.t.sex_code.to_numpy(float)]
    return describe(v,c,r.d,r.g)


def split_fields(fields):
    blocks={k:np.array([z==k or z.startswith(k) for z in fields]) for k in FOOD}
    check(np.all(np.vstack(list(blocks.values())).sum(0)==1),"food blocks")
    return blocks


def exposure(r):
    d,q,tr,ev,spec=r.parts[:5]
    train=p.ex.predictors(q.loc[tr])
    index=q.index[ev].intersection(d.index)
    design=p.ex.predictors(pd.concat([r.all,q.loc[index]],verify_integrity=True))
    block=split_fields(list(train))
    v=train.to_numpy(float)
    w=design.to_numpy(float)
    y=d.loc[tr,"fiber"].to_numpy(float)
    actual=d.loc[index,"fiber"].to_numpy(float)
    baseline=spec["predicted"]
    portions=p.ex.transform(w,baseline["scale"])*np.asarray(baseline["weights"])
    expected=portions.sum(1)+baseline["intercept"]
    check(np.allclose(expected[:len(r.all)],r.a.raw[:,0]),"proxy")
    ok=np.isfinite(actual)
    original=float(np.corrcoef(actual[ok],expected[len(r.all):][ok])[0,1])
    out={}
    for k,cols in block.items():
        piece=portions[:len(r.all),cols].sum(1)
        if np.std(piece)<1.e-8:
            continue
        new,_=foods.model(v[:,~cols],y,w[:,~cols])
        val=float(np.corrcoef(actual[ok],new[len(r.all):][ok])[0,1])
        row={"validation":val,"partSD":float(piece.std(ddof=1)),
             "corr":float(np.corrcoef(expected[:len(r.all)],piece)[0,1])}
        for key,x in (("drop",new[:len(r.all)]),("part",piece)):
            z=p.io.dosage(x)[r.sel]
            item,u,_=st.single(r.c,z,r.d,r.z,r.dy,r.g)
            row[key]=item["gap"]
            if key=="drop":
                a,b,_=st.single(r.c,r.x,r.d,r.z,r.dy,r.g)
                row["difference"]=st.compare(a["gap"],b,item["gap"],u)
        out[k]=row
    p.st.correct([item[k] for item in out.values() for k in ("part","drop","difference")],"holm",size=18)
    return dict(n=int(ok.sum()),r=original,results=out)


def main():
    p.prepare()
    p.result("pe_windows")
    r=p.cohort()
    home=baseline(r)
    for k,h in home.items():
        print("EARLY",k,*h["n"],p.nums(*h["raw"],*h["med"],h["beta"],h["scaled"],h["p"],h["holm"]))
    each=exposure(r)
    print("EXTERNAL",each["n"],p.nums(each["r"]))
    for k,h in each["results"].items():
        print("ITEM",k,p.nums(h["validation"],h["partSD"],h["corr"],
                      *[h[i][j] for i in ("part","drop","difference") for j in ("beta","p","holm")]))
    p.write(__file__,dict(early=home,exposure=each),["pe_windows"])


if __name__=="__main__":
    main()
