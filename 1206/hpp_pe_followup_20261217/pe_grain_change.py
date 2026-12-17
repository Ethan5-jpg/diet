"""What changed in two observed diaries outside paired-serum families?

Separate a signed difference of two fiber sources from the amounts moving
in opposite directions. Neither measure establishes an intentional swap.
Do not split the small newly affirmative group into reported cell counts.
"""
import pe_core as p
import pe_expanded as ex
import pe_records as rec
import pe_grains as gr
import pe_stats as st
import serum_refit as boot
import numpy as np
import pandas as pd
from inventory import PID,FAM,check

SEED=872131
DRAWS=4999


def food(t,u,v):
    h=t.copy()
    h["gut_date"]=pd.NaT
    days=rec.da.daily(h)
    data=[]
    for stage,ref in ((p.co.FIRST,u),(p.co.AWAY,v)):
        q=days.loc[days.research_stage.eq(stage)]
        check((q.groupby(PID).size().reindex(h.index)==ref.days).all(),"all eligible days")
        parts=[]
        for start in range(0,len(t),400):
            b=h.iloc[start:start+400]
            parts.append(gr.partition(b,q.loc[q[PID].isin(b.index)],ref.loc[b.index,"fiber"].to_numpy(float)))
        data.append(np.concatenate([np.stack([gr.three(x) for x in a]) for a in parts],axis=1))
    return data


def shifts(x,y):
    veg,grain,rest=(y-x).T
    toward=(grain-veg)/2
    paired=np.where(grain*veg<0,np.sign(grain)*np.minimum(abs(grain),abs(veg)),0.)
    # Positive = grains rose and vegetable fiber declined.
    return dict(veg=veg,grain=grain,other=rest,tilt=toward,opposite=paired)


def change(c,d,g,x,y,count=True):
    raw=shifts(x,y)
    baseline=dict(veg=x[:,0],grain=x[:,1],other=x[:,2],tilt=(x[:,1]-x[:,0])/2)
    if count:
        for sign,name in ((1,"more_grain"),(-1,"more_vegetable")):
            v=sign*raw["opposite"]
            for threshold in (0,1):
                out=(v>0) if threshold==0 else (v>=threshold)
                if min(np.bincount(out[d==i].astype(int),minlength=2).min() for i in (0,1))>=10:
                    raw[name+str(threshold)]=out.astype(float)
    results={}
    for name,z in raw.items():
        test=st.test(c,d,z,g)[0]
        a=dict(test=test,means=[float(z[d==i].mean()) for i in (0,1)],
               median=[float(np.median(z[d==i])) for i in (0,1)])
        if name in baseline:
            w=baseline[name]
            a["early"]=[float(w[d==i].mean()) for i in (0,1)]
            a["late"]=[float((w+z)[d==i].mean()) for i in (0,1)]
            a["first"]=st.test(c,d,w,g)[0]
            a["prior"]=st.test(np.c_[c,x],d,w+z,g)[0]
        results[name]=a
    return results


def bootstrap(g,d,x,y):
    info=shifts(x,y)
    v=np.stack(list(info.values()),axis=1)
    def calc(i):
        a,b=v[i[d[i]==0]],v[i[d[i]==1]]
        return np.r_[b.mean(0),b.mean(0)-a.mean(0),np.median(b,axis=0)]
    obs=calc(np.arange(len(g)))
    samples=[]
    for j in range(DRAWS):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,j]))
        i,=boot.indices([g],rng)
        if 0<d[i].sum()<len(i):
            samples.append(calc(i))
    keys=[s+"."+k for s in ("yes","gap","median") for k in info]
    check(len(samples)>=.99*DRAWS,"group coverage")
    ci=np.quantile(samples,[.025,.975],axis=0).T
    return dict(draws=len(samples),rows={k:dict(beta=float(b),ci=t.tolist())
        for k,b,t in zip(keys,obs,ci,strict=True)})


def main():
    p.prepare()
    p.result("pe_expanded")
    p.result("pe_grains")
    host,q0,q1,a,b=ex.pool()
    use=ex.subsets(q0,q1,a,b)
    h=host.loc[use["past"]]
    check(len(h)==963,"broad pairs")
    u,v=a.loc[h.index],b.loc[h.index]
    x,y=food(h,u,v)
    yr=(u["first"]-pd.Timestamp("2019-01-01")).dt.days/365.25
    gap=(v["first"]-u["first"]).dt.days/365.25
    c=np.c_[np.ones(len(h)),h.age_calendar_years,h.sex_code,yr,np.cos(2*np.pi*yr),
            np.sin(2*np.pi*yr),gap,u.days,v.days].astype(float)
    g=p.groups(h[FAM])
    labels={}
    res={}
    tests=[]
    for tag,what,j in (("past","past",0),("early","past_strict",0),("odd","past",1),
            ("even","past",2),("new","new",0)):
        mask=use[what].loc[h.index].to_numpy(bool)
        form=q1 if tag=="new" else q0
        d=form.loc[h.index[mask],p.co.STABLE].ne(0).to_numpy(float)
        gg=p.groups(g[mask])
        labels[tag]=[int(len(d)-d.sum()),int(d.sum()),int(gg.max()+1)]
        check(min(labels[tag])>=10,"no small groups")
        z=change(c[mask],d,gg,x[j,mask],y[j,mask],tag!="new")
        tests.extend(a[k] for a in z.values() for k in ("test","first","prior") if k in a)
        res[tag]=z
        print("COHORT",tag,*labels[tag],flush=True)
        if tag=="new":
            small=bootstrap(gg,d,x[j,mask],y[j,mask])
    p.st.correct(tests,"holm")
    print("TESTS",len(tests),sum(a["holm"]<.05 for a in tests))
    for tag,items in res.items():
        for name,val in items.items():
            if tag not in ("past","new") and name not in ("tilt","opposite","grain","more_grain0"):
                continue
            test=val["test"]
            print("FOOD",tag,name,p.nums(*val["means"],*val["median"],test["beta"],*test["ci"],
                test["p"],test["holm"]))
            if "first" in val and tag in ("past","new"):
                print("MEANS",tag,name,p.nums(*val["early"],*val["late"],*[val[s][k] for s in
                      ("first","prior") for k in ("beta","p","holm")]))
    for k,z in small["rows"].items():
        print("NEW",k,p.nums(z["beta"],*z["ci"]))
    p.write(__file__,dict(rows=res,groups=labels,small=small,seed=SEED,draws=DRAWS),
        ["pe_expanded","pe_grains"])


if __name__=="__main__":
    main()
