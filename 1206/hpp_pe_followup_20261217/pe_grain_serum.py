"""Compare grain with vegetable fiber per g/1000 kcal in the PE sample.

Use only actual, quality-controlled late diaries with early stool and paired PE.
A retrospective measure for concordance. Also include early cooked reports
as an additional predictor, keeping its original timing and a separate unit.
"""
import pe_core as p
import pe_grains as gr
import pe_stats as st
import pe_lipids as lip
import pe_cooked as ck
import pe_records as rec
import numpy as np
from inventory import PID,check

ENDPOINTS=("PE","pe_36:3")
CLOCK=("prior","change","conditioned")


def contrast(c,x,z,d,y,g):
    # Parameterize the grain-for-vegetable contrast directly. The second
    # term is V+G, so all other contributions and total fiber are held fixed.
    v=np.c_[x[:,1],x[:,0]+x[:,1],x[:,2:]]
    md=v*d[:,None]
    w=v*z[:,None]
    b,u,weight,rank,e=p.st.fit(np.c_[c,z,d,z*d,v,md],np.c_[w,w*d[:,None]],y,g)
    k=v.shape[1]
    vec=np.eye(k)
    def calc(r):
        f=p.st.interval(b[k:]@r,u[:,k:]@r)
        f.update(no=float(b[:k]@r),yes=float((b[:k]+b[k:])@r))
        return f
    out=dict(swap=calc(vec[0]),veg=calc(vec[1]),grain=calc(vec[0]+vec[1]))
    if k==4:
        out["report"]=calc(vec[3])
    residual=weight[k]/(weight[k]@weight[k])
    score=np.bincount(g,weights=residual*(e+b[k]*residual))
    out["rank"]=int(rank)
    return out,score


def data(r):
    a=rec.da.daily(r.t)
    u=rec.summaries(r.t,a)
    ok=u.density.notna().to_numpy()
    t=r.t.loc[ok]
    days=a.loc[a.research_stage.eq(p.co.AWAY)&a[PID].isin(t.index)]
    sources=gr.partition(t,days,u.loc[ok,"density"].to_numpy(float))[0]
    check(len(t)==84,"paired PE diaries")
    raw=r.raw[r.sel][ok]
    z=np.log1p(np.c_[raw.sum(1),raw]/.0001)
    prior=np.log1p(ck.codes(t)[ck.COOK])
    y={k:v[ok] for k,v in lip.panels(r).items() if k in ENDPOINTS}
    check(len(y)==2 and all(np.isfinite(q).all() for q in y.values()),"matched PE")
    extra=np.c_[np.log(u.loc[ok,"kcal"]),u.loc[ok,"days"],(u.loc[ok,"start"]-t.y1).dt.days]
    return r.c[ok],r.d[ok],p.groups(r.g[ok]),sources,z,y,prior,extra


def models(c,d,g,src,z,y,prior,extra):
    rows={}
    swap=[]
    scores=[]
    joint=[]
    report=[]
    count=[]
    allrows=np.isfinite(d)
    for label,v,sel,h in (("three",gr.three(src),allrows,c),("five",gr.broad(src),allrows,c),
            ("timing",gr.three(src),allrows,np.c_[c,extra]),("both",gr.three(src),np.isfinite(prior),c)):
        x=v[sel]
        if label=="both":
            x=np.c_[x,p.io.dosage(prior[sel])]
        gg,labels=p.pd.factorize(g[sel])
        for k,name in enumerate(("triad",*p.LABELS)):
            m=p.io.dosage(z[sel,k])
            for molecule,raw in y.items():
                b=p.scaled(raw[sel])
                for phase in CLOCK:
                    a=p.precov(h[sel],d[sel],b,phase)
                    out,score=contrast(a,x,m,d[sel],p.series(b)[phase],gg)
                    full=np.zeros(int(g.max()+1))
                    full[labels]=score
                    scores.append(full)
                    swap.append(out["swap"])
                    joint.extend([out["veg"],out["grain"]])
                    if "report" in out:
                        report.append(out["report"])
                    out.update(n=len(x))
                    rows[".".join((label,name,molecule,phase))]=out
    st.signs(swap,scores)
    for items in (joint,report):
        p.st.correct(items,"holm")
    for items in (swap,joint,report):
        count.append([len(items),sum(r["holm"]<.05 for r in items)])
    return rows,count


def main():
    p.prepare()
    p.result("pe_sources")
    p.result("pe_source_lag")
    args=data(p.cohort())
    c,d,g,x,*_=args
    profile=[]
    for name,v in zip(("veg","whole","bread","other_grain","grain","all_other"),
            [*x[:,:4].T,*gr.three(x)[:,1:].T],strict=True):
        a=st.test(np.ones((len(d),1)),d,v,g)[0]
        a.update(name=name,no=float(v[d==0].mean()),yes=float(v[d==1].mean()))
        profile.append(a)
        print("PROFILE",name,p.nums(a["no"],a["yes"],a["beta"],*a["ci"],a["p"]))
    p.st.correct(profile,"holm")
    rows,count=models(*args)
    print("SCOPE",count,sum(r["swap"]["maxp"]<.05 for r in rows.values()))
    for k,t in rows.items():
        v=t["swap"]
        if ((k.startswith("three.") or ".triad." in k) and not k.endswith("prior")
            or min(v["p"],t["veg"]["p"],t["grain"]["p"])<.01):
            print("DIARY",k,t["n"],p.nums(t["veg"]["beta"],t["grain"]["beta"],
                v["no"],v["yes"],v["beta"],*v["ci"],v["p"],v["holm"],v["maxp"],
                *([t["report"]["beta"],t["report"]["p"]] if "report" in t else [])))
    p.write(__file__,dict(profile=profile,rows=rows,count=count,draws=st.DRAWS,seed=st.SEED),
        ["pe_sources","pe_source_lag"])


if __name__=="__main__":
    main()
