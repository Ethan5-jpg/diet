"""Test within-history portion contrasts, their difference and baseline PE.

Use one interaction equation with either shared or history-specific nuisance
slopes. Keep the household signs aligned across all contrasts, including
both history groups. This directly checks whether a small nominal P for a
within-history slope bears out with restricted wild inference.
"""
import pe_core as p
import pe_portions as dose
import pe_wild as w
import numpy as np
import pandas as pd
from inventory import check

SEED=626804


def inference(c,v,y,g,signs,unit):
    a,r,*_=p.st.fit(c,v[:,None],y,g)
    row=p.st.interval(a[0]*unit,r[:,0]*unit)
    n=len(y)
    q=p.orthogonal(c)
    resid=v-q@(q.T@v)
    nf=int(g.max()+1)
    block=np.eye(nf)[g].T
    factor=np.sqrt(nf/(nf-1.)*(n-1.)/(n-q.shape[1]-1.))
    obs=row["beta"]/row["se"]
    check(unit>0 and np.isclose(obs,w.studentize(y[:,None],q,resid,block,factor)[0]),"t match")
    null=y-q@(q.T@y)
    values=[]
    for j in range(0,len(signs),384):
        b=null[:,None]*signs[j:j+384,g].T
        values.append(w.studentize(b,q,resid,block,factor))
    draws=np.abs(np.concatenate(values))
    check(np.isfinite(draws).all(),"finite wild t")
    row.update(t=float(obs),wild=float((1+sum(draws>=abs(obs)-1.e-10))/(len(draws)+1)),
               df=n-q.shape[1]-1)
    return row,draws


def contrasts(c,x,z,d,y,g,signs,unit):
    common=np.c_[c,d,x,z,x*d,z*d]
    u=x*z
    items={"no":(d*u,(1-d)*u),"yes":((1-d)*u,d*u),"gap":(u,d*u)}
    rows={}
    maximum=np.zeros(len(signs))
    for key,(other,target) in items.items():
        rows[key],draws=inference(np.c_[common,other],target,y,g,signs,unit)
        maximum=np.maximum(maximum,draws)
    check(np.isclose(rows["gap"]["beta"],rows["yes"]["beta"]-rows["no"]["beta"]),"group contrast")
    return rows,maximum


def main():
    p.prepare()
    earlier=p.result("pe_portions")["rows"]
    p.result("pe_pair_roles")
    r=p.cohort()
    a=r.raw[r.sel]
    markers=dict(T=a.sum(1),RE=a[:,0]+a[:,2],E=a[:,2])
    diary=w.prep.attach(r)[0]["full"].hot_weight.to_numpy(float)
    foods=dict(form=(np.log1p(w.ck.codes(r.t)[w.ck.COOK]),np.log1p([2.,4.])),
               item=(diary,np.array([0.,50.])))
    pair=w.lip.panels(r)["pe_36:3"]
    allsigns=2*np.random.default_rng(SEED).integers(0,2,size=(w.DRAWS,r.nf),dtype=np.int8)-1
    maxima=np.zeros(len(allsigns))
    records={}
    for name,(raw,units) in foods.items():
        keep=np.isfinite(raw)&np.isfinite(pair).all(1)
        d=r.d[keep]
        g,fam=pd.factorize(r.g[keep])
        x,u=dose.standardize(raw[keep],units)
        y=p.scaled(pair[keep])
        base=r.controls["basic"][keep]
        full=r.c[keep]
        cases=dict(shared=full,basic=np.c_[base,base*d[:,None]],split=np.c_[full,full*d[:,None]])
        for marker,m in markers.items():
            a=m[keep]
            limits=np.quantile(a,[.25,.75],method="nearest")
            z,v=dose.standardize(np.log1p(a/.0001),np.log1p(limits/.0001))
            mult=(u[1]-u[0])*(v[1]-v[0])
            for model,c in cases.items():
                start=".".join((name,marker,model))
                for phase,target in p.series(y).items():
                    q=p.precov(c,d,y,phase)
                    rows,t=contrasts(q,x,z,d,target,g,allsigns[:,fam],mult)
                    maxima=np.maximum(maxima,t)
                    for role,row in rows.items():
                        k=start+"."+phase+"."+role
                        records[k]=row
                        if model=="shared" and phase in ("change","conditioned"):
                            term=role if role=="gap" else role+"_delta"
                            ref=earlier[".".join((name,marker,phase,"linear",term))]
                            check(all(np.isclose(ref[tag],row[tag]) for tag in ("beta","se")),"anchor")
                for role in ("no","yes","gap"):
                    pre,follow,change=[records[start+"."+tag+"."+role]["beta"]
                                       for tag in ("prior","follow","change")]
                    check(np.isclose(follow-pre,change),"time sum")
            print("FINISH",name,marker,len(records),flush=True)
    check(len(records)==216,"full family")
    p.st.correct(list(records.values()),"holm")
    h=p.adjusted([v["wild"] for v in records.values()])
    for (key,a),value in zip(records.items(),h):
        a["holm_wild"]=float(value)
        a["maximum"]=float((1+np.sum(maxima>=abs(a["t"])-1.e-10))/(1+len(maxima)))
        if (".T." in key or a["maximum"]<.10 or a["holm_wild"]<.10 or
            (key.endswith(".yes") and ".shared." in key)):
            print("TEST",key,a["df"],p.nums(a["beta"],*a["ci"],a["p"],a["holm"],
                  a["wild"],a["maximum"],a["holm_wild"]))
    print("ALL",len(records),*[sum(v[k]<.05 for v in records.values())
          for k in ("holm","maximum","holm_wild")])
    p.write(__file__,dict(rows=records,seed=SEED,draws=len(maxima)),["pe_portions","pe_pair_roles"])


if __name__=="__main__":
    main()
