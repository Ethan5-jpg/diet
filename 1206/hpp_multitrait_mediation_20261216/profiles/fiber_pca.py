"""Do unsupervised serum and CGM components recover the matched signals?

Use only assay values in training families to fit principal components.
Do not orient components to the microbial score or to the exposure.
In the separate evaluation families, test the first five and decompose
the original untrimmed score coefficient on the same response scale into
the portions spanned by those axes and the remainder. Earlier blood and
sensor outcomes are timing comparators, not downstream endpoints.
    python -B profiles/fiber_pca.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_anchor as a
import fiber_forward as f
import fiber_preexposure as h
import fiber_partition as p
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from paths import clipped, zscore, many, orthogonal, adjusted

OUT=WORK/"fiber_pca"
COUNT=5


def directions(z,k=COUNT):
    center=z.mean(0)
    v=z-center
    val,w=np.linalg.eigh(v.T@v)
    order=np.argsort(val)[::-1][:k]
    check(len(order)==k and val[order[-1]]>1.e-9,"nondegenerate axes")
    w=w[:,order]
    sign=np.sign(w[np.argmax(abs(w),axis=0),np.arange(k)])
    return center,w*sign,val[order]/val.sum()


def components(train,test,weight,labels):
    center,w,share=directions(train)
    u=test-center
    beta=w.T@weight
    pcs=u@w
    projected=pcs*beta
    tail=u@(weight-w@beta)
    total=u@weight
    check(np.allclose(projected.sum(1)+tail,total),"additive projection")
    train_partial=(train-center)@w@beta
    explained=float(train_partial.var()/((train-center)@weight).var())
    ranked=[]
    for j in range(COUNT):
        top=np.argsort(-np.abs(w[:,j]))[:6]
        ranked.append({labels[i]:float(w[i,j]) for i in top})
    return (pcs,projected,tail,total),dict(share=share.tolist(),loadings=ranked,explained=explained)


def design(t,tr,ev,ab,d):
    y=s.training_panel(d.loc[d.role.eq("discovery")]).loc[d.index[tr]]
    train=d.loc[tr]
    recipe=a.profiles(train,y,a.training_score(train,ab[tr]))
    check(s.fingerprint(recipe)==s.get(a.OUT/"estimates.json")["training"]["hash"],"definition")
    check(not set(train[FAM])&set(t[FAM]) and ev.loc[t.index].all(),"training overlap")
    raw=s.assemble(t,[k for cols,_,_,_ in recipe.values() for k in cols])
    check(raw.index.equals(t.index),"assessment alignment")
    active=train.device.notna().to_numpy()
    data={}
    for k in a.TRAITS:
        cols,lim,weight,n=recipe[k,"fiber"]
        x,cov=s.scale_apply(y[cols].to_numpy(float),lim)
        m,seen=s.scale_apply(raw[cols].to_numpy(float),lim)
        active &= cov>=s.MIN_FRACTION
        check(seen.min()>=s.MIN_FRACTION and np.allclose(m@weight,t["score_"+k]),"assay replay")
        data[k]=x,m,weight,cols
    check(n==active.sum(),"training rows")
    return {k:components(x[active],m,weight,cols) for k,(x,m,weight,cols) in data.items()}


def evaluate(c,x,gut,g,values):
    pcs,projected,tail,total=values
    sd=total.std(ddof=1)
    matrix=np.column_stack([zscore(clipped(pcs)),zscore(total),projected/sd,tail/sd])
    labels=(["pc"+str(j+1) for j in range(COUNT)]+["untrimmed"]+
            ["part"+str(j+1) for j in range(COUNT)]+["remainder"])
    r=many(orthogonal(c),x,gut,matrix,g)
    check(np.isclose(r["ab"][COUNT],r["ab"][COUNT+1:].sum()),"coefficient identity")
    return {k:dict(ab=float(r["ab"][i]),p=float(r["joint"][i]),se=float(r["sab"][i]))
            for i,k in enumerate(labels)}


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=h.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(h.__file__)),"sample")
    d,cal,tr,ev,ab,_=f.input_data()
    v,meta=a.anchors(d,tr,ev,ab)
    z=cal["fatmass"].loc[v.index]
    t=v.loc[a.eligible(v,z,"with_cgm")&p.support(d,cal).loc[v.index]]
    check(meta==s.get(parent)["profiles"],"anchors")
    features=design(t,tr,ev,ab,d)
    cov=a.cov_blocks(t,z.loc[t.index],"with_cgm")
    g,units=pd.factorize(t[FAM])
    ext=np.column_stack([cov["size"],clipped(t[p.NUT].to_numpy(float)),t[s.BEHAV+s.MED].to_numpy(float)])
    x,gut=zscore(clipped(t[["fiber","m_fwd"]].to_numpy(float))).T
    rows={scope:{k:evaluate(c,x,gut,g,values) for k,(values,_) in features.items()}
          for scope,c in zip(h.MODELS,(cov["common"],ext),strict=True)}
    tests=[v for row in rows.values() for results in row.values() for v in results.values()]
    for v,q in zip(tests,adjusted([w["p"] for w in tests]),strict=True):
        v["holm"]=float(q)
    print("PCA",len(t),len(units),len(tests))
    for k,(_,stats) in features.items():
        print(k,np.round(stats["share"],4),"explained",round(stats["explained"],4))
        for j,tab in enumerate(stats["loadings"]):
            print(k,j+1," ".join("%s=%+.3f"%(name,v) for name,v in list(tab.items())[:4]))
    for key,page in rows.items():
        for k,tab in page.items():
            print(key,k," ".join("%+.4f/%.3g"%(v["ab"],v["holm"]) for v in list(tab.values())[:COUNT]))
            print(key,k,"total, components, rest"," ".join("%+.4f"%v["ab"] for v in list(tab.values())[COUNT:]))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),n=len(t),families=len(units),
                    planned=len(tests),components={k:v[1] for k,v in features.items()},panels=rows))
    print("PCA VERIFIED",sha(dest))


if __name__=="__main__":
    main()
