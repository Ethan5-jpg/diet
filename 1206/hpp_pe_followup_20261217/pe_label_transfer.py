"""Tag agreement and household transfer of cooked-vegetable diary models.

Both instruments are available for the same 79 paired-PE participants.
Repeat the original prediction pipeline for the weight of explicitly cooked
items, under three label rules. Reusing the post-blood diary is a timing
sensitivity check. It is not prospective out-of-sample prediction.
"""
import pe_core as p
import pe_preparation as prep
import pe_cooked as ck
import pe_generalization as cv
import pe_vegetable as veg
import pe_flank as flank
import pe_stats as st
import numpy as np
from inventory import PID,check


def labels(r):
    q=veg.daily(r.t,p.co.AWAY)
    h=veg.means(r.t,q)
    t=r.t.loc[h.days.ge(3)]
    days=q.loc[q[PID].isin(t.index)].sort_values([PID,"date"])
    a=prep.events(t,days)
    codes={k:prep.tag(a,k) for k in ("full","union","short")}
    frames={k:prep.table(days,a,k)[0].reindex(r.t.index) for k in codes}
    weights={k:v.hot_weight.to_numpy(float) for k,v in frames.items()}
    valid=np.isfinite(weights["full"]+weights["union"]+weights["short"])
    x,w,b=[weights[n][valid] for n in codes]
    count=lambda use:p.count(a.loc[use,PID].drop_duplicates().notna())
    full=codes["full"]=="hot"
    both=codes["union"]=="hot"
    mass=a.weight_g.fillna(0.).to_numpy()
    meta=dict(n=int(valid.sum()),moved=count(full!=both),
        gained=count(~full&both),lost=count(full&~both),
        fraction=float(mass[both&~full].sum()/mass[both].sum()),
        agreement=np.corrcoef(np.c_[x,w,b].T).tolist(),
        average=[float(v.mean()) for v in (x,w,b)])
    return frames,h,meta


def compare(r,frames):
    survey=np.log1p(ck.codes(r.t)[ck.COOK])
    c=np.c_[r.c[:,:-3],r.t[p.pa.risk.SIZE].to_numpy(float)]
    y=r.pairs["pe"][r.sel]
    z=r.a.raw[r.sel,3]
    out={}
    for k in ("full","short","union"):
        x=frames[k].hot_weight.to_numpy(float)
        ok=np.isfinite(survey+x)
        g=p.groups(r.g[ok])
        a={ck.COOK:survey[ok],"veg":x[ok]}
        out[k]=cv.run(c[ok],r.d[ok],y[ok,1]-y[ok,0],g,a,{"triad":z[ok]},None)
    return out


def pairs(r,frames):
    tests=[]
    out={}
    for key in ("full","short"):
        a,b=[frames[k].hot_weight.to_numpy(float) for k in ("union",key)]
        use=np.isfinite(a+b)
        y=p.scaled(r.y[use])
        g=p.groups(r.g[use])
        d=r.d[use]
        u,w,z=p.io.dosage(np.c_[a,b,r.a.raw[r.sel,3]][use]).T
        for clock in ("change","conditioned"):
            c=p.precov(r.c[use],d,y,clock)
            target=p.series(y)[clock]
            first,l,_=st.single(c,u,d,z,target,g)
            second,m,_=st.single(c,w,d,z,target,g)
            j=dict(contrast=st.compare(first["gap"],l,second["gap"],m))
            out[key+"."+clock]=j
            tests.append(j["contrast"])
    p.st.correct(tests,"holm")
    return out


def timed(r):
    q=veg.daily(r.t,p.co.AWAY)
    q=q.loc[q.date.gt(q[PID].map(r.t.y1))&q.date.lt(q[PID].map(r.t.gut2_date))]
    h=veg.means(r.t,q)
    t=r.t.loc[h.days.ge(3)]
    q=q.loc[q[PID].isin(t.index)]
    a=prep.events(t,q)
    cook=np.log1p(ck.codes(r.t)[ck.COOK])
    post=flank.late(r)
    out={}
    for label in ("full","union"):
        w=prep.table(q,a,label)[0].hot_weight.reindex(r.t.index).to_numpy(float)
        ok=np.isfinite(cook+w)&np.isfinite(post).all(1)
        x=p.io.dosage(np.c_[cook,w][ok]).T
        z=[flank.axes(v[ok]) for v in (r.raw[r.sel],post)]
        out[label]=dict(n=int(ok.sum()),rows=flank.same(r.c[ok],r.d[ok],p.scaled(r.y[ok]),
                                                    p.groups(r.g[ok]),x,z))
    return out


def main():
    p.prepare()
    p.result("pe_generalization")
    p.result("pe_hot")
    r=p.cohort()
    frames,h,info=labels(r)
    print("AGREEMENT",info,flush=True)
    b=pairs(r,frames)
    for k,v in b.items():
        z=v["contrast"]
        print("RULE",k,p.nums(z["beta"],*z["ci"],z["p"],z["holm"]))
    t=timed(r)
    for label,q in t.items():
        for k,v in q["rows"].items():
            print("TIMING",label,q["n"],k,
              *[p.nums(v[j]["gap"]["beta"],v[j]["gap"]["p"],v[j]["gap"]["maxp"]) for j in ("00","01","10","11")],
              p.nums(v["10-11"]["p"],v["00-10"]["p"]))
    a=compare(r,frames)
    for k,v in a.items():
        for j,item in v["rows"].items():
            print("CV",k,j,v["n"],item["wins"],p.nums(item["gain"]["pct"],*item["gain"]["ci"],
                    item["base_v_mean"]["pct"],item["added_v_mean"]["pct"]))
    p.write(__file__,dict(agreement=info,cv=a,timing=t,diff=b),["pe_generalization","pe_hot"])


if __name__=="__main__":
    main()
