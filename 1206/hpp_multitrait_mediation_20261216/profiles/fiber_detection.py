"""Check sensitivity of the early serum signal to incomplete detection.

Compare the full score, a score trained only on presence indicators, and
dense assay panels using complete rows in both training and assessment.
Select the panels by training detection frequency alone. Also replay the
original projection on the identical restricted rows. Complete cases can
be selected by biology or measurement. No missing-at-random assumption.
    python -B profiles/fiber_detection.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_anchor as a
import fiber_forward as f
import fiber_partition as p
import fiber_pca as pc
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from paths import clipped, zscore, many, orthogonal, adjusted
from scores import confounders

OUT=WORK/"fiber_detection"
RATES={"all":0.,"p95":.95,"p975":.975,"p99":.99,"p995":.995,"complete":1.}
MODELS=("core","full")


def support(x,y,rate):
    cols=np.isfinite(x).mean(0)>=rate
    train=np.isfinite(x[:,cols]).all(1)
    test=np.isfinite(y[:,cols]).all(1)
    return cols,train,test


def indicator(x,y,c,gut):
    a=np.isfinite(x).astype(float)
    b=np.isfinite(y).astype(float)
    m,sd=a.mean(0),a.std(0)
    ok=sd>1.e-9
    check(ok.sum()>0,"missing patterns")
    w=s.ridge_direction(((a-m)[:,ok]/sd[ok]),gut,c)
    return (b-m)[:,ok]/sd[ok]@w


def prepare(d,cal,tr,ev,ab):
    t=d.loc[tr]
    v,meta=a.anchors(d,tr,ev,ab)
    z=cal["fatmass"].loc[v.index]
    test=v.loc[a.eligible(v,z,"with_cgm")&p.support(d,cal).loc[v.index]]
    dev=s.training_panel(d.loc[d.role.eq("discovery")]).loc[t.index]
    oof=a.training_score(t,ab[tr])
    spec=a.profiles(t,dev,oof)
    check(s.fingerprint(spec)==meta["hash"],"early serum definition")
    cols,limits,b,n=spec["lipid","fiber"]
    cgm=spec["cgm","fiber"][0]
    raw=dev[cols].to_numpy(float)
    obs=s.assemble(test,cols)
    check(obs.index.equals(test.index),"measurement alignment")
    raw_test=obs[cols].to_numpy(float)
    x,f1=s.scale_apply(raw,limits)
    y,_=s.scale_apply(raw_test,limits)
    f2=np.isfinite(dev[cgm].to_numpy(float)).mean(1)
    valid=t.device.notna().to_numpy()&(f1>=s.MIN_FRACTION)&(f2>=s.MIN_FRACTION)
    u=t.loc[valid]
    check(len(u)==n and test[FAM].nunique()>=f.MIN and not set(u[FAM])&set(test[FAM]),"families")
    fiber,gut=zscore(clipped(np.column_stack([u.fiber,oof[valid]]))).T
    c=np.column_stack([confounders(u,np.ones(len(u),bool),True),u[s.FOLD].to_numpy(float),
                       fiber,f1[valid],f2[valid]])
    check(np.allclose(s.ridge_direction(x[valid],gut,c),b) and np.allclose(y@b,test.score_lipid),
          "locked projection")
    cov=a.cov_blocks(test,z.loc[test.index],"with_cgm")
    full=np.column_stack([cov["size"],clipped(test[p.NUT].to_numpy(float)),
                          test[s.BEHAV+s.MED].to_numpy(float)])
    return (raw[valid],raw_test,x[valid],y,c,gut,b,u[FAM].to_numpy(),
            test,(cov["common"],full))


def estimates(t,x,cov,ok):
    q=t.loc[ok]
    g,ids=pd.factorize(q[FAM])
    item=dict(n=len(q),nf=len(ids))
    if len(ids)<f.MIN:
        return item
    fiber,gut=zscore(clipped(q[["fiber","m_fwd"]].to_numpy(float))).T
    names=[k for k,y in x.items() if np.std(clipped(y[ok]))>1.e-10]
    if not names:
        return item
    values=zscore(clipped(np.column_stack([x[k][ok] for k in names])))
    results=item["models"]={}
    for key,c in zip(MODELS,cov,strict=True):
        d=orthogonal(c[ok])
        r=many(d,fiber,gut,values,g)
        results[key]={k:dict(a=float(r["a"]),b=float(r["b"][j]),ab=float(r["ab"][j]),
                            p=float(r["joint"][j]),se=float(r["sab"][j])) for j,k in enumerate(names)}
    return item


def analyze(data):
    raw,obs,x,y,c,gut,b,families,test,cov=data
    ref=y@b
    mask=indicator(raw,obs,c,gut)
    complete=np.ones(len(y),bool)
    rows={"indicators":estimates(test,dict(reference=ref,mask=mask),cov,complete)}
    extra=np.column_stack([cov[1],clipped(mask)])
    rows["indicator_adjusted"]=estimates(test,dict(reference=ref),(np.column_stack([cov[0],clipped(mask)]),extra),complete)
    for k,rate in RATES.items():
        cols,tr,ev=support(raw,obs,rate)
        meta=dict(columns=int(cols.sum()),training=int(tr.sum()),nf_train=len(set(families[tr])))
        results={"original":ref}
        if meta["columns"]>=3:
            results["restricted"]=y[:,cols]@b[cols]
            if meta["nf_train"]>=f.MIN:
                check(np.isfinite(raw[tr][:,cols]).all() and np.isfinite(obs[ev][:,cols]).all(),"complete")
                weight=s.ridge_direction(x[tr][:,cols],gut[tr],c[tr])
                results["refit"]=y[:,cols]@weight
        else:
            rows[k]=dict(**meta,n=0,nf=0)
            continue
        rows[k]=dict(**meta,**estimates(test,results,cov,ev))
    tests=[v for block in rows.values() for table in block.get("models",{}).values() for v in table.values()]
    size=(3*len(RATES)+3)*len(MODELS)
    for v,q in zip(tests,adjusted([w["p"] for w in tests],size=size),strict=True):
        v["holm"]=float(q)
    return rows,size


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=pc.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(pc.__file__)),"components")
    data=prepare(*f.input_data()[:5])
    rows,size=analyze(data)
    print("DETECTION",len(data[0]),len(data[1]),size)
    for label,page in rows.items():
        print(label,"columns",page.get("columns"),"train",page.get("training"),"test",page["n"],page["nf"])
        for k,tab in page.get("models",{}).items():
            print(k," ".join("%s %+.4f/%.4g"%(tag,v["ab"],v["holm"]) for tag,v in tab.items()))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),planned=size,panels=rows))
    print("DETECTION VERIFIED",sha(dest))


if __name__=="__main__":
    main()
