"""Time-ordered serum panel with observed diet reports, two parallel taxa and paired lipids.

The binary reports can overlap. Non-consumers with explicit zero amount are
included as reference. Reported type is missing for a positive amount with
no recognized type. No later diary is used as a prospective exposure.
"""
import gbase as g
from gbase import p,check,FAM
import pandas as pd
import numpy as np

CHOICES={"white":"bread1","brown":"bread2","whole":"bread3","other":"bread4",
         "flakes":"cereal1","oatmeal":"cereal3","granola":"cereal4"}
QUANTITY=("bread","cereal")
KEYS=(*QUANTITY,*CHOICES)
MIN=60
MIN_BINARY=10


def reports(t):
    v=p.ex.predictors(t)
    x=v[list(QUANTITY)].copy()
    for k,src in CHOICES.items():
        food=src[:-1]
        cols=[food+str(i) for i in p.ex.CODES[food]]
        known=v[cols].sum(1)>0
        zero=v[food].eq(0)
        x[k]=v[src].where((known&~zero)|(~known&zero))
    return x


def exposure(v,binary):
    if binary:
        return v-v.mean()
    return p.io.dosage(v)


def eligible(x,binary):
    return len(x)>=MIN and (not binary or min(x.sum(),len(x)-x.sum())>=MIN_BINARY)


def outcomes(t,waves,recipe,molecules=False):
    if not molecules:
        pairs,count=p.cs.panels(t,waves,recipe)
        out={k:pairs[k] for k,n in sorted(count.items()) if n>=4}
        out["all"]=pairs["all"]
        out["profile"]=t[["serum0","serum1"]].to_numpy(float)
        return out
    names,limits,_,_=recipe
    out=[]
    for q in waves:
        a=q.loc[t.index,names].to_numpy(float)
        # Undo mean fill. Both measurements must be real for each analyte.
        z=p.io.s.scale_apply(a,limits)[0]
        out.append(np.where(np.isfinite(a),z,np.nan))
    y=np.stack(out,axis=1)
    return {k.split(":",1)[1]:y[:,:,j] for j,k in enumerate(names)}


def inputs():
    a,t,(_,waves,_,parts),ab=p.pa.serum()
    taxa=parts[6]
    logs=g.logeb(ab,taxa)
    recipe=parts[-2][("lipid","fiber")]
    x=reports(t)
    check(np.allclose(x.bread,p.ex.predictors(t).bread),"weekly bread")
    return dict(t=t,c=a.controls["full"],basic=a.controls["basic"],family=t[FAM].to_numpy(),
                logs=logs,x=x,classes=outcomes(t,waves,recipe),molecules=outcomes(t,waves,recipe,True),
                ab=ab,taxa=taxa,waves=waves,recipe=recipe)


def model_input(v,xkey,yraw=None,controls="c",subset=None,binary=None):
    use=(xkey in CHOICES) if binary is None else binary
    x=v["x"][xkey].to_numpy(float)
    ok=np.isfinite(x)
    if yraw is not None:
        ok&=np.isfinite(yraw).all(1)
    if subset is not None:
        ok&=subset
    if not eligible(x[ok],use):
        return
    z=exposure(x[ok],use)
    m=p.io.dosage(v["logs"][ok])
    c=v[controls][ok]
    h=p.groups(v["family"][ok])
    y=None if yraw is None else p.scaled(yraw[ok])
    check(np.isfinite(c).all() and np.isfinite(m).all(),"finite model")
    return c,z,m,h,y


def marginal(c,x,m,h):
    rows={}
    for i,name in enumerate(g.SPECIES):
        b,u,*_=p.st.fit(c,x[:,None],m[:,i],h)
        rows[name]=p.st.interval(b[0],u[:,0])
    return rows


def estimate(c,x,m,h,y,phase="conditioned"):
    # L (first blood) follows X and precedes M. E[M|X,C] in the
    # intervention analogue is marginal over L. A conditional-a version
    # is a different estimand, also retained. Use both bacteria together.
    prior,follow=y.T
    z=np.c_[c,prior] if phase=="conditioned" else c
    outcome=p.series(y)[phase]
    a=marginal(c,x,m,h)
    conditional=marginal(z,x,m,h) if phase=="conditioned" else a
    b,u,*_=p.st.fit(z,np.c_[x,m],outcome,h)
    total=p.st.fit(z,x[:,None],outcome,h)[0][0]
    residual=total-b[0]-sum(conditional[k]["beta"]*b[j+1] for j,k in enumerate(g.SPECIES))
    check(abs(residual)<1.e-8,"parallel path identity")
    out={}
    di=np.c_[x,m,x[:,None]*m]
    inter,ui,*_=p.st.fit(z,di,outcome,h)
    for j,k in enumerate(g.SPECIES):
        second=p.st.interval(b[j+1],u[:,j+1])
        mod=p.st.interval(inter[j+3],ui[:,j+3])
        med=dict(beta=float(a[k]["beta"]*second["beta"]),p=max(a[k]["p"],second["p"]))
        both=dict(beta=float(a[k]["beta"]*mod["beta"]),p=max(a[k]["p"],mod["p"]))
        out[k]=dict(a=a[k],conditional_a=conditional[k],b=second,modify=mod,indirect=med,index=both,
                    given=float(conditional[k]["beta"]*second["beta"]))
    return dict(n=len(x),nf=int(h.max()+1),taxa=out,direct=float(b[0]),total=float(total),
                joint=p.st.wald(b[1:],u[:,1:]),interaction=p.st.wald(inter[3:],ui[:,3:]))


def correct(rows,size=None):
    ps=[v["p"] for v in rows]
    for label,method in [("q","bh"),("holm","holm")]:
        for v,q in zip(rows,p.adjusted(ps,method=method,size=size)):
            v[label]=float(q)
    return [len(rows),sum(r["p"]<.05 for r in rows),sum(r["q"]<.05 for r in rows),
            sum(r["holm"]<.05 for r in rows)]


def screen(v,ys):
    rows={}
    for k in v["x"]:
        for name,y in ys.items():
            a=model_input(v,k,y)
            if a is not None:
                rows[k+"|"+name]=estimate(*a)
    n=len(v["x"].columns)*len(ys)
    counts={}
    for metric in ("indirect","modify","index","b"):
        tests=[(k+"|"+j,r[metric]) for k,w in rows.items() for j,r in w["taxa"].items()]
        counts[metric]=correct([v for _,v in tests],2*n)
        print("TEST",metric,counts[metric],"of",2*n)
        for label,e in sorted(tests,key=lambda z:z[1]["p"])[:5]:
            code,j=label.rsplit("|",1)
            w=rows[code]
            t=w["taxa"][j]
            print(metric,label,w["n"],g.show(e["beta"],e["p"],e["q"],e["holm"],t["a"]["beta"],t["a"]["p"],
                  t["b"]["beta"],t["b"]["p"]))
    for field in ("joint","interaction"):
        tests=[r[field] for r in rows.values()]
        counts[field]=correct(tests,n)
        print("TWO",field,counts[field],"of",n)
        for label,row in sorted(rows.items(),key=lambda z:z[1][field]["p"])[:3]:
            e=row[field]
            print(field,label,g.show(e["p"],e["q"],e["holm"]))
    return dict(rows=rows,counts=counts,family=n)
