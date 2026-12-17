"""Selected diary-TG path on the paired cohort and stricter pre-diary cohort.

Refit the fiber-trained direction and resample whole families. In addition
to the learned-score moderated indirect contrast, use Shannon itself as
the intermediate. All time contrasts use the same people and scales.
No serum lipidomics replacement, no adjustment here for endpoint selection.
"""
import study_io as io
import diary_tg as dg
import panels as pa
import refit_joint as rj
import decompose as de
import serum_refit as h
import resampling as rr
import numpy as np
import pandas as pd
from inventory import FAM,check
from scores import EPS,confounders
from paths import orthogonal

DRAWS=1999
SEED=981014
FOCUS=("shannon_product","shannon_gap","via_h_both","via_h_mid","mid","mediated_int")


def effects(c,raw,y):
    v=io.dosage(raw)
    x,m,div,p=v.T
    out=rj.evaluate(c,v,y,y[:,:1])
    for stage,cov,z in (("prior",c,y[:,0]),("follow",c,y[:,1]),("change",c,y[:,1]-y[:,0]),
                        ("conditioned",np.c_[c,y[:,0]],y[:,1])):
        q=orthogonal(cov)
        mat=np.c_[x,div,x*div,z]
        s=mat-q@(q.T@mat)
        a=s[:,0]@s[:,1]/(s[:,0]@s[:,0])
        direct,b,d=de.coefficients(s[:,:3],s[:,3])
        check(np.isclose(out[stage+".shannon_product"],d),"product")
        out.update({stage+".via_h_"+key:value for key,value in
                    dict(a=a,b=b,both=a*d,mid=a*b,low_x=a*(b-.5*d),high_x=a*(b+.5*d),
                         slope25=direct+d*np.quantile(div,.25),slope75=direct+d*np.quantile(div,.75)).items()})
    return out


def prepare():
    d,cal,tr,ev,ab,_=pa.f.input_data()
    train=d.loc[tr]
    z=cal["tg"]
    panel={}
    union=d.index[:0]
    for key in ("stool","diary"):
        t=d.loc[dg.eligible(d,z,key,True)]
        w=z.loc[t.index]
        if t[FAM].nunique()<80:
            continue
        y=pa.f.measures(w,"tg",key)
        c=pa.p.terms(t,w,key)[2]
        raw=t[["fiber","m_fwd","gut_shannon","panel3"]].to_numpy(float)
        check(w[key+"_date"].lt(t["first"] if key=="diary" else t.gut_date).all(),"earliest")
        panel[key]=(t,c,raw,y)
        union=union.union(t.index,sort=False)
        print("PANEL",key,len(t),t[FAM].nunique(),*[float(v.dt.days.median()) for v in
              (t["first"]-w[key+"_date"],t.gut_date-t["last"],w.later_date-t.gut_date)],flush=True)
    check(not set(train[FAM])&set(d.loc[union,FAM]),"training overlap")
    logs=np.ascontiguousarray(np.log(np.vstack([ab[tr],ab[d.index.get_indexer(union)]])+EPS).T)
    obs=np.ascontiguousarray((ab[tr]>0).T,dtype=np.float32)
    recipe=logs,obs,confounders(train,np.ones(len(train),bool)),train[["fiber"]].to_numpy(float)
    g=pd.factorize(train[FAM])[0]
    gt=pd.factorize(d.loc[union,FAM])[0]
    indices={k:t.index.get_indexer(union) for k,(t,*_) in panel.items()}
    def draw(rng):
        im,=h.indices([g],rng)
        it,=h.indices([gt],rng)
        m=rr.ridge(*recipe,im,len(train)+np.arange(len(union)))[0][:,0]
        if rng is None:
            check(np.allclose(m,d.loc[union,"m_fwd"]),"trained score")
        res={}
        for k,(_,cov,raw,y) in panel.items():
            row=it[indices[k][it]>=0]
            idx=indices[k][row]
            v=raw[idx].copy()
            v[:,1]=m[row]
            ans=effects(cov[idx],v,y[idx])
            res.update({k+"."+name:value for name,value in ans.items()})
        return res
    return draw


def main():
    io.preflight()
    source=io.result("diary_tg")["rows"]
    draw=prepare()
    original=draw(None)
    focus=[]
    for k,r in original.items():
        ref,time,key=k.split(".")
        if key=="shannon_product":
            row=source["tg."+ref+".full.all."+time]
            check(np.isclose(row["beta"],r),"TG reproduction")
        if key in FOCUS and time!="prior":
            focus.append(k)
    reps=[]
    for i in range(1,DRAWS+1):
        reps.append(draw(np.random.default_rng(np.random.SeedSequence([SEED,i]))))
        if i==1 or i%200==0:
            print("DRAW",i,flush=True)
    r=de.summary(original,reps,focus)
    print("CONTRASTS",len(focus))
    for k,item in r["rows"].items():
        if k in focus or k.startswith("stool.conditioned.via_h") or k.startswith("stool.follow.shannon_"):
            print(k,*[round(v,6) for v in (item["value"],*item["ci"],*item.get("sim",[]))])
    io.save(__file__,dict(seed=SEED,**r),
            ["diary_tg.py","interaction_stats.py","panels.py","decompose.py","dxa_timing.py","refit_joint.py"],
            ["diary_tg"])


if __name__=="__main__":
    main()
