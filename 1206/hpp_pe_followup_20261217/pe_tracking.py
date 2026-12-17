"""Independent repeat-diary checks for vegetable fiber and B. adolescentis.

Repeat on the identical 690 people, using several abundance definitions,
separate detection from nonzero changes, remove or include concurrent foods,
and separate fiber density from grams. These data do not provide paired PE.
"""
import pe_core as p
import pe_stats as st
import pe_longitudinal as ln
import pe_vegetable as veg
import numpy as np
import pandas as pd
from inventory import check,PID
from scores import EPS
from scipy.stats import norm,rankdata


def paired_sources(t):
    data=[]
    for stage,prefix in ((p.co.FIRST,""),(p.co.AWAY,"r_")):
        q=veg.daily(t,stage)
        v=q.groupby(PID).agg(x=("vf","mean"),total=("density","mean"),grams=("veg","mean"),
                 days=("date","size"),start=("date","min"),end=("date","max")).reindex(t.index)
        check(np.allclose(v.total,t[prefix+"fiber"]) and v.start.eq(t[prefix+"first"]).all()
              and v.end.eq(t[prefix+"last"]).all(),"diet transfer")
        for j in (0,1):
            v["split"+str(j)]=q.loc[q.groupby(PID).cumcount()%2==j].groupby(PID).vf.mean()
        data.append(v)
    return data


def species(ab,idx,ref):
    v=ab[:,idx]
    log=np.log(v+.0001)
    return dict(log=log,small=np.log(v+.00001),large=np.log(v+.001),
                relative=v,root=np.sqrt(v),presence=(v>0).astype(float),
                clr=log-np.log(ab+.0001).mean(1),ref=log-np.log(ab[:,ref]+.0001).mean(1))


def rank(x):
    return norm.ppf((rankdata(x)-.5)/len(x))


def robust(t,q,g,c,dy):
    d=p.io.s.joined()
    a,names=p.io.s.abundance(d)
    before=a[d.index.get_indexer(t.index)]
    after=ln.sh.track.second(t,names)
    idx=p.panel_indices(names)
    # The reference is defined by detection frequency, without dietary or outcome data.
    ref=(a>0).mean(0)>=.5
    ref[idx]=False
    check(ref.sum()>=3,"common taxa")
    pre,post=paired_sources(t)
    old=species(before,idx[1],ref)
    new=species(after,idx[1],ref)
    present=(old["presence"]+new["presence"])==2
    delta={k:new[k]-w for k,w in old.items()}
    a0=old["log"]
    ds=post[["x","total","grams","split0","split1"]]-pre[["x","total","grams","split0","split1"]]
    x=ds.x.to_numpy(float)
    m=delta["log"]
    allrows=np.ones(len(g),bool)
    diet=ds.total.to_numpy(float)
    y=p.io.dosage(m)
    check(np.allclose(y,dy[:,4]),"taxon identity")
    rows={}
    def add(tag,exposure,outcome,design,mask=allrows):
        n=int(mask.sum())
        if n<50:
            return
        a=p.io.dosage(np.asarray(exposure)[mask])
        b=p.io.dosage(np.asarray(outcome)[mask])
        item=st.test(design[mask],a,b,p.groups(g[mask]))[0]
        item.update(n=n,nf=int(len(np.unique(g[mask]))))
        rows[tag]=item
    for k,v in delta.items():
        add(k,x,v,c)
    check(np.isclose(rows["log"]["beta"],-.161175,atol=.00001),"change replay")
    add("both_present",x,m,c,present)
    add("rank",rank(x),rank(m),c)
    add("native_grams",ds.grams,m,c)
    add("nonveg_control",x,m,np.c_[c,p.io.dosage(diet-x)])
    add("total_control",x,m,np.c_[c,p.io.dosage(diet)])
    add("minimal",x,m,np.c_[np.ones(len(t)),t.age_calendar_years,t.sex_code,t.r_gap])
    add("no_other_nutrients",x,m,c[:,:-4])
    add("prior",x,m,np.c_[c,p.io.dosage(a0),p.io.dosage(pre.x.to_numpy())])
    add("terminal",post.x,new["log"],np.c_[c,p.io.dosage(a0),p.io.dosage(pre.x.to_numpy())])
    add("raw_level",pre.x,a0,c[:,:-4])
    long=pre.days.ge(6).to_numpy()&post.days.ge(6).to_numpy()
    for tag in ("x","split0","split1"):
        add("six_days_"+tag,ds[tag],m,c,long)
    for role in ("discovery","reserved","outside"):
        add(role,x,m,c,t.role.eq(role).to_numpy(bool))
    allow,early,h=ln.history(t,q)
    for tag,sel in (("stable",allow&(h==0)),("changed",allow&(h==1)),
                ("other",allow&q[p.co.STABLE].eq(2).to_numpy(bool)),("before",early)):
        add(tag,x,m,c,sel)
    p.st.correct(list(rows.values()),"holm")
    return dict(rows=rows,nref=int(ref.sum()),present=p.count(present),
        split_r=float(np.corrcoef(ds.split0[long],ds.split1[long])[0,1]))


def main():
    p.prepare()
    p.result("pe_longitudinal")
    t,q,g,c,dy=ln.paired()
    out=robust(t,q,g,c,dy)
    print("INFO",out["nref"],out["present"],out["split_r"])
    for k,v in out["rows"].items():
        print(k,v["n"],p.nums(v["beta"],*v["ci"],v["p"],v["holm"]))
    p.write(__file__,out,["pe_longitudinal"])


if __name__=="__main__":
    main()
