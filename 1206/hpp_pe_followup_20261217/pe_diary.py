"""Compare the early questionnaire and real diary interactions on identical people.

The diary is a later measurement, typically after the second blood draw.
Estimate a measurement comparison, not an effect of later intake on earlier PE.
"""
import pe_core as p
import pe_stats as st
import pe_records as rec
import pe_taxa as tx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from inventory import check,PID


def risks(t):
    c=t[["age_calendar_years","sex_code"]].to_numpy(float)
    return np.c_[np.ones(len(c)),c]


def agreement(a,b,d,g):
    # Comparisons in native grams per 1000 kcal. A is externally predicted.
    out={}
    for key,mask in (("all",np.ones(len(d),bool)),("stable",d==0),("changed",d==1)):
        if mask.sum()<10:
            continue
        x=a[mask]
        y=b[mask]
        out[key]=dict(n=len(x),means=[float(v.mean()) for v in (x,y,y-x)],
             sds=[float(v.std(ddof=1)) for v in (x,y,y-x)],r=float(np.corrcoef(x,y)[0,1]),
             rho=float(spearmanr(x,y).statistic))
    out["delta"]=st.test(np.ones((len(d),1)),d,b-a,g)[0]
    return out


def compare(r,v):
    sel=v.density.notna().to_numpy()
    t=r.t.loc[sel]
    d=r.d[sel]
    min_n=min(d.sum(),len(d)-d.sum())
    if min_n<15 or len(t)<50:
        return dict(n=p.count(sel))
    y=p.scaled(r.y[sel])
    g=p.groups(r.g[sel])
    a=t.x_predicted.to_numpy(float)
    b=v.loc[sel].density.to_numpy(float)
    z=p.io.dosage(r.a.raw[r.sel,3][sel])
    x=p.io.dosage(a)
    h=p.io.dosage(b)
    c=r.c[sel]
    data=dict(n=len(g),nf=int(g.max()+1),changed=int(d.sum()),agreement=agreement(a,b,d,g),
              corr_product=float(np.corrcoef(x*z,h*z)[0,1]))
    rows={}
    scores=[]
    tests=[]
    for k,target in p.series(y).items():
        adj=p.precov(c,d,y,k)
        old,u,_=st.single(adj,x,d,z,target,g)
        act,w,s=st.single(adj,h,d,z,target,g)
        delta=st.compare(act["gap"],w,old["gap"],u)
        tests.append(act["gap"])
        scores.append(s)
        # Fully crossed model with both exposure proxies at the same time.
        cc=np.c_[adj,z,d,d*z,x,d*x,h,d*h]
        beta,inf,*_=p.st.fit(cc,np.c_[x*z,h*z,x*d*z,h*d*z],target,g)
        joint=[p.st.interval(beta[j],inf[:,j]) for j in (2,3)]
        rows[k]=dict(early=old,diary=act,difference=delta,joint=joint)
    st.signs(tests,scores)
    p.st.correct([r["difference"] for r in rows.values()],"holm")
    data["rows"]=rows
    return data


def choices(t,q):
    return dict(primary=rec.summaries(t,q),strict_after=rec.summaries(t,q,lo=1,hi=90),
                week=rec.summaries(t,q,minimum=7),split_a=rec.summaries(t,q,minimum=2,parity=0),
                split_b=rec.summaries(t,q,minimum=2,parity=1),
                pre=rec.summaries(t,q,hi=-1))


def method_checks(r,v):
    ok=v.density.notna().to_numpy()
    t=r.t.loc[ok]
    g=p.groups(r.g[ok])
    d=r.d[ok]
    y=p.scaled(r.y[ok])
    q=v.loc[ok]
    lag=(q.start-t.y1).dt.days.to_numpy(float)
    adj=np.c_[r.c[ok],np.log(q.kcal),q.days,lag]
    xx=p.io.dosage(q.density.to_numpy(float))
    zz=p.io.dosage(r.a.raw[r.sel,3][ok])
    markers=tx.axis(r.ab[r.sel][ok],r.raw[r.sel][ok])
    vals={"extended":(adj,xx,zz),"basic":(r.controls["basic"][ok],xx,zz),
          "grams":(adj,p.io.dosage(q.grams.to_numpy(float)),zz),
          "ratio":(r.c[ok],p.io.dosage(q.ratio.to_numpy(float)),zz)}
    for k in [*p.LABELS,"omit_bromii","omit_adolescentis","omit_rectale"]:
        vals[k]=(r.c[ok],xx,markers[k])
    out={}
    tests=[]
    for k,(c,x,z) in vals.items():
        out[k]=v=st.phase(c,x,d,z,y,g)
        tests.extend(w["gap"] for w in v.values())
    p.st.correct(tests,"holm")
    return out


def main():
    p.prepare()
    p.result("pe_windows")
    r=p.cohort()
    q=rec.da.daily(r.t)
    sets=choices(r.t,q)
    runs={k:compare(r,t) for k,t in sets.items()}
    base=runs["primary"]
    print("DIARY",base["n"],base["nf"],base["changed"],"PRODUCT",round(base["corr_product"],4))
    for k,item in base["agreement"].items():
        if k!="delta":
            print(k,item["n"],p.nums(*item["means"],*item["sds"],item["r"],item["rho"]))
        else:
            print("DIFF",p.nums(item["beta"],*item["ci"],item["p"]))
    for k,row in base["rows"].items():
        j=row["diary"]
        a=j["gap"]
        b=row["difference"]
        print("PAIR",k,p.nums(row["early"]["gap"]["beta"],j["stable"]["beta"],j["changed"]["beta"],
            a["beta"],*a["ci"],a["p"],a["maxp"],b["beta"],b["p"],b["holm"],*[u["beta"] for u in row["joint"]]))
    checks=method_checks(r,sets["primary"])
    for k,sub in runs.items():
        if "rows" in sub:
            a=sub["rows"]["change"]["diary"]["gap"]
            print("WINDOW",k,sub["n"],p.nums(a["beta"],*a["ci"],a["p"]))
        else:
            print("WINDOW",k,sub["n"])
    for k,item in checks.items():
        print("CHECK",k,p.nums(*[row["gap"][j] for a,row in item.items()
                              if a in ["change","conditioned"] for j in ("beta","p","holm")]))
    p.write(__file__,dict(runs=runs,checks=checks),["pe_windows"])


if __name__=="__main__":
    main()
