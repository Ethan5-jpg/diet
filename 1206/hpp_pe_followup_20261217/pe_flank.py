"""Matched diary and stool contrasts around the PE endpoint.

Run identical regressions on fixed rows across all four combinations of
earlier/later measurements. A second stool after the blood draw is a timing
comparison, not a mediator of that earlier serum measurement.
"""
import pe_core as p
import pe_stats as st
import pe_cooked as cook
import pe_diary as diary
import pe_records as rec
import numpy as np
import pandas as pd
from inventory import check
from scipy.stats import spearmanr


def late(r):
    ab,idx=p.pa.sf.stool(r.t,r.parts[6],p.co.AWAY)
    t=r.t.loc[idx]
    ok=t.gut2_date.gt(t.y1)
    v=ab[:,p.panel_indices(r.parts[6])]
    b=pd.DataFrame(v,index=idx,columns=p.LABELS).where(ok,axis=0).reindex(r.t.index)
    return b.to_numpy(float)


def axes(raw):
    return p.io.dosage(np.log1p(np.column_stack([raw,raw.sum(1)])/.0001))


def same(c,d,y,g,x,v):
    results={}
    scores=[]
    alltests=[]
    diffs=[]
    for clock,target in (("change",y[:,1]-y[:,0]),("conditioned",y[:,1])):
        control=p.precov(c,d,y,clock)
        for j,name in enumerate((*p.LABELS,"triad")):
            one={}
            errors={}
            for i,exposure in enumerate(x):
                for k,m in enumerate(v):
                    label=str(i)+str(k)
                    row,w,s=st.single(control,exposure,d,m[:,j],target,g)
                    one[label]=row
                    errors[label]=w
                    scores.append(s)
                    alltests.append(row["gap"])
            for a,b in (("00","01"),("00","10"),("10","11"),("01","11")):
                k=a+"-"+b
                one[k]=st.compare(one[a]["gap"],errors[a],one[b]["gap"],errors[b])
                diffs.append(one[k])
            results[clock+"."+name]=one
    st.signs(alltests,scores)
    p.st.correct(diffs,"holm")
    return results


def evaluate(r,a,b):
    use=a.density.notna().to_numpy()&np.isfinite(b).all(1)
    g=p.groups(r.g[use])
    d=r.d[use]
    x=p.io.dosage(np.c_[r.t.x_predicted,a.density][use]).T
    v=[axes(raw[use]) for raw in [r.raw[r.sel],b]]
    row=same(r.c[use],d,p.scaled(r.y[use]),g,x,v)
    t=r.t.loc[use]
    return dict(n=len(g),nf=int(g.max()+1),changed=int(d.sum()),
            gap=float((t.gut2_date-t.y1).dt.days.median()),
            end_before_stool=p.count(a.loc[use].end.lt(t.gut2_date)),
            correlations=[float(np.corrcoef(i,j)[0,1]) for i,j in zip(v[0].T,v[1].T)],rows=row)


def check_windows(r,sets):
    results={}
    main=[]
    for k,f in sets.items():
        mask=f.density.notna().to_numpy()
        d=r.d[mask]
        if len(d)<50 or min(d.sum(),len(d)-d.sum())<15:
            continue
        z=axes(r.raw[r.sel][mask])
        c=r.c[mask]
        g=p.groups(r.g[mask])
        dy=p.series(p.scaled(r.y[mask]))["change"]
        x=p.io.dosage(f.loc[mask].density.to_numpy(float))
        u=p.io.dosage(r.t.loc[mask].x_predicted.to_numpy(float))
        v=np.c_[c,np.log(f.loc[mask].kcal),f.loc[mask].days,
                (f.loc[mask].start-r.t.loc[mask].y1).dt.days]
        a,_,_=st.single(c,u,d,z[:,2],dy,g)
        h=cook.fit_influence(c,x,z[:,2],d,dy,g)
        b,_,_=st.single(c,x,d,z[:,2],dy,g)
        compare=cook.both(c,x,u,z[:,2],d,dy,g)
        b2,_,_=st.single(v,x,d,z[:,2],dy,g)
        joint,_,_=st.moderation(c,x,d,z[:,:3],dy,g,p.LABELS)
        results[k]=dict(n=len(d),stable=b["stable"],changed=b["changed"],reference=a["gap"],
                        diary=h,extended=b2["gap"],difference=compare["contrast"],joint=joint)
        main.extend([h["ordinary"],b2["gap"],compare["contrast"],joint["rectale"]["gap"]])
    p.st.correct(main,"holm")
    return results


def main():
    p.prepare()
    p.result("pe_diary")
    r=p.cohort()
    q=rec.da.daily(r.t)
    sets=diary.choices(r.t,q)
    v=evaluate(r,sets["primary"],late(r))
    print("COMMON",*[v[k] for k in ("n","nf","changed","gap","end_before_stool")],p.nums(*v["correlations"]))
    for k,a in v["rows"].items():
        print("MATCH",k,p.nums(*[a[j]["gap"][w] for j in ("00","01","10","11") for w in ("beta","p","maxp")]))
        print("DIFF",k,p.nums(*[a[j][w] for j in ("00-01","00-10","10-11","01-11") for w in ("beta","p","holm")]))
    b=check_windows(r,sets)
    for k,a in b.items():
        s=a["diary"]
        j=a["joint"]
        z=s["ordinary"]
        print("DIARY",k,a["n"],p.nums(a["reference"]["beta"],a["stable"]["beta"],a["changed"]["beta"],
                 z["beta"],*z["ci"],z["p"],z["holm"],a["extended"]["beta"],a["extended"]["p"],
                 a["difference"]["p"]))
        print("STRESS",k,p.nums(s["low"],s["high"],s["huber"],s["largest"],s["effective"],
                j["rectale"]["gap"]["beta"],j["rectale"]["gap"]["p"],j["equality"]["p"]))
    p.write(__file__,dict(common=v,windows=b),["pe_diary"])


if __name__=="__main__":
    main()
