"""Clarify the cornflakes-or-branflakes interaction on PC 40:8 and CoQ10.

Check candidate specificity, support and robust alternatives after screening.
Follow-up lipid and pooled intensity adjustments are diagnostics only.
"""
import gbase as g
import gassay as u
import gserum as a
import gfocal as f
import gmed as med
from gbase import p,check
import numpy as np
import pandas as pd

KEYS=("pc_40:8","coenzyme_q10")
DRAWS=4999


def diagnostics(v,key,vals):
    y=vals[key]
    x=v["x"].flakes.to_numpy(float)
    ok=np.isfinite(y).all(1)&np.isfinite(x)
    m=v["logs"][ok]
    z=x[ok]
    t=v["t"].loc[ok]
    a=v["x"].loc[ok]
    freq=g.count(z>0)
    out=dict(n=int(ok.sum()),exposed=freq,households=g.count(t.loc[z>0,g.FAM].drop_duplicates().notna()),
        other_type=g.count((z>0)&((a.oatmeal+a.granola)>0)),nunique=[int(np.unique(w).size) for w in y[ok].T],
        positive=[g.count(w>0) for w in y[ok].T],detected=[g.count(w>0) for w in m[z>0].T])
    if isinstance(freq,int):
        out["quantile"]={str(b):np.quantile(m[z==b,0],[.25,.5,.75]).tolist() for b in (0,1)}
    q=np.column_stack([vals[k][:,1] for k in KEYS])
    shared=ok&np.isfinite(q).all(1)
    out["lipid_r"]=float(np.corrcoef(q[shared].T)[0,1])
    return out


def comparisons(v,key,vals):
    y=vals[key]
    x=v["x"].flakes.to_numpy(float)
    ok=np.isfinite(y).all(1)&np.isfinite(x)
    t=v["t"].loc[ok]
    ys=p.scaled(y[ok])
    h=p.groups(t[g.FAM])
    x=x[ok]-x[ok].mean()
    m=p.io.dosage(v["logs"][ok])
    c=np.c_[v["c"][ok],ys[:,0]]
    wet=v["x"].loc[ok,["oatmeal","granola"]].to_numpy(float)
    check(np.isfinite(wet).all(),"other types")
    out={}
    u=wet-wet.mean(0)
    brom=p.io.dosage(np.log1p(v["ab"][ok,p.panel_indices(v["taxa"])[0]]/.0001))
    alt=KEYS[1-KEYS.index(key)]
    q=vals[alt][ok]
    keep=np.isfinite(q).all(1)
    nonpc=[v["molecules"][j] for j in v["recipe_keys"] if not j.startswith(("pc_","coenzyme"))]
    glob=np.nanmean(np.stack(nonpc,axis=0),axis=0)[ok]
    for tag,cov in [("other_types",u),("other_mod",np.c_[u,u*m[:,0,None],u*m[:,1,None]]),
         ("bromii",np.c_[brom,brom*x]),("global",glob),("history",t[p.co.STABLE].isin([1,2]).to_numpy(float))]:
        out[tag]=f.fit(np.c_[c,cov],x,m,h,ys[:,1])
    out["alt"]=f.fit(np.c_[c[keep],p.scaled(q[keep])],x[keep],m[keep],p.groups(h[keep]),ys[keep,1])
    w=ys.copy()
    w=np.clip(w,*np.quantile(w,[.025,.975],axis=0))
    out["trimmed"]=f.fit(np.c_[v["c"][ok],w[:,0]],x,m,h,w[:,1])
    valid=np.isfinite(y[:,1])&v["x"].flakes.notna().to_numpy()
    xt=v["x"].flakes.to_numpy(float)[valid]
    out["any_follow"]=f.fit(v["c"][valid],xt-xt.mean(),p.io.dosage(v["logs"][valid]),
                          p.groups(v["family"][valid]),p.zscore(y[valid,1]))
    return out


def main():
    g.prepare()
    old=g.result("grain_assay")["strict"]["screen"]
    v=a.inputs()
    v["recipe_keys"]=list(v["molecules"])
    post=f.late(v)
    vals=u.readings(v["t"],KEYS)
    v["molecules"].update(vals)
    v["waves"]=[pd.DataFrame({"lipid:"+k:t[:,j] for k,t in vals.items()},index=v["t"].index)
                for j in (0,1)]
    result={}
    for i,key in enumerate(KEYS):
        info=diagnostics(v,key,vals)
        print("INFO",key,info,flush=True)
        rows={z:f.fit(c,x,m,h,y) for z,c,x,m,h,y in f.candidates(v,"flakes",key,post)}
        rows.update(comparisons(v,key,vals))
        _,_,args=med.arrays(v,"flakes",key)
        boot=med.bootstrap(*args,185720+i,DRAWS)
        check(np.isclose(old["rows"]["flakes|"+key]["taxa"]["E"]["modify"]["beta"],
                         rows["primary"]["E"]["beta"]),"native interaction")
        for name,w in rows.items():
            print("FITS",key,name,w["n"],g.show(*[w[j][k] for j in g.SPECIES for k in ("beta","p")],
                  w["both"]["p"],w["difference"]["p"]))
        print("SLOPE",key,*[med.contrast(rows["primary"]["E"][z]) for z in ("q25","q75")])
        print("BOOT",key,*[med.contrast(boot["results"]["E."+k]) for k in ("ab","interaction","index")])
        result[key]=dict(meta=info,fits=rows,bootstrap=boot)
    g.write(__file__,result,["grain_assay"])


if __name__=="__main__":
    main()
