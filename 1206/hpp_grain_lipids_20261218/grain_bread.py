"""Stress tests for the selected bread by E. rectale interaction.

Keep all follow-up measurements regardless of the first lipid. Test baseline
availability, separated subsets and heterogeneity using common scales.
Assess alternative forms and competition from dietary type, D and timing.
No missing intensity is filled in as an observed value.
"""
import gbase as g
import gresample as r
import gserum as a
import gfocal as f
from gbase import p,check
import numpy as np
import pandas as pd


def test(c,x,m,h,y):
    u=f.fit(c,x,m,h,y)
    u.update(rank=int(p.orthogonal(np.c_[c,x,m,x[:,None]*m]).shape[1]))
    return u


def coverage(v):
    t=v["t"]
    y=v["molecules"]["pce_38:5"]
    valid=np.isfinite(y[:,0])
    check(np.isfinite(y[:,1]).all() and int(valid.sum())==92,"availability")
    x=p.io.dosage(v["x"].bread.to_numpy(float))
    m=p.io.dosage(v["logs"])
    basic,c=v["basic"],v["c"]
    h=p.groups(v["family"])
    outcome=p.zscore(y[:,1])
    rows={}
    rows["measured"]=test(c,x,m,h,valid.astype(float))
    for key,z in (("basic",basic),("full",c)):
        rows[key]=test(z,x,m,h,outcome)
    # Baseline indicator plus centered L for those with observed L. The
    # contribution of observed L is set to zero outside that group.
    prior=np.where(valid,y[:,0]-np.nanmean(y[:,0]),0.)
    rows["pattern"]=test(np.c_[c,valid,prior],x,m,h,outcome)
    groups=t[g.FAM]
    fresh=~valid&~groups.isin(groups[valid]).to_numpy()
    for tag,i in (("complete",valid),("later_only",~valid),("other_families",fresh)):
        if i.sum()>=30:
            rows[tag]=test(basic[i],x[i],m[i],p.groups(h[i]),outcome[i])
    d=(~valid).astype(float)
    design=np.c_[x,m,x[:,None]*m]
    b,u,_=r.delete(np.c_[basic,basic*d[:,None],design],design*d[:,None],outcome,h)
    diff=[p.st.interval(b[j],u[:,j]) for j in (-2,-1)]
    check(np.isclose(rows["later_only"]["E"]["beta"]-rows["complete"]["E"]["beta"],b[-2]),"unrestricted gap")
    for key,w in rows.items():
        print("Y1",key,w["n"],w["nf"],g.show(w["E"]["beta"],*w["E"]["ci"],w["E"]["p"],w["B"]["beta"],w["B"]["p"]))
    print("GAP",g.show(*[t[k] for t in diff for k in ("beta","p")]))
    return dict(rows=rows,diff=diff)


def variants(v):
    y=v["molecules"]["pce_38:5"]
    ok=np.isfinite(y).all(1)
    t=v["t"].loc[ok]
    c,x,m,h,y=a.model_input(v,"bread",y)
    z=np.c_[c,y[:,0]]
    age,sex,prior=c[:,1],c[:,3],y[:,0]
    def cross(w):
        return np.c_[x,m]*w[:,None]
    amount=np.expm1(v["x"].bread.to_numpy(float)[ok])
    w=v["x"].loc[ok,["white","brown","whole","other"]]
    typed=w.fillna(0.).to_numpy(float)
    hist=t[p.co.STABLE]
    d=hist.isin([1,2]).to_numpy(float)
    history=np.c_[z,~hist.isin([0,1,2]),d,cross(d)]
    ab=v["ab"][ok]
    k=p.panel_indices(v["taxa"])
    brom=p.io.dosage(np.log1p(ab[:,k[0]]/.0001))
    other=p.io.dosage(t.x_predicted.to_numpy(float))
    estimates={}
    full=np.c_[cross(age),cross(sex),cross(prior),x*x,m*m]
    for tag,add in [("ref",x*0),("age",cross(age)),("sex",cross(sex)),("prior",cross(prior)),
                    ("prior_x",prior*x),("prior_m",prior[:,None]*m),("dose",x*x),
                    ("gut",m*m),("all_curvature",np.c_[m*m,x*x]),
                    ("all_cross",full[:,:9]),("full",full),
                    ("type",np.c_[typed,w.isna().any(axis=1)]),("type_mod",np.c_[typed,typed*m[:,0,None],
                         typed*m[:,1,None],w.isna().any(axis=1)]),
                    ("other_food",np.c_[other,cross(other)]),("bromii",np.c_[brom,brom*x]),
                    ("history",history[:,z.shape[1]:])]:
        estimates[tag]=test(np.c_[z,add],x,m,h,y[:,1])
    for tag,values in [("weekly",p.io.dosage(amount)),("ranks",f.rank(amount)[:,0]),
                       ("log_untrimmed",p.zscore(np.log1p(amount)))]:
        estimates[tag]=test(z,values,m,h,y[:,1])
    for label,mask in [("positive",amount>0),("middle",(x>=np.quantile(x,.05))&(x<=np.quantile(x,.95))),
                       ("both_detected",(v["logs"][ok]>0).all(1))]:
        if mask.sum()>=55:
            estimates[label]=test(z[mask],x[mask],m[mask],p.groups(h[mask]),y[mask,1])
    for key,row in estimates.items():
        print("FORM",key,row["n"],row["rank"],g.show(row["E"]["beta"],row["E"]["se"],row["E"]["p"],row["B"]["beta"],row["B"]["p"]))
    return dict(rows=estimates,weekly=np.quantile(amount,[.25,.5,.75]).tolist(),
                sd=float(p.clipped(np.log1p(amount)).std(ddof=1)))


def main():
    g.prepare()
    old=g.result("grain_focus")["cases"]["pcether"]
    v=a.inputs()
    obs=coverage(v)
    res=variants(v)
    print("DOSE",res["weekly"],res["sd"])
    for x,y in (("ref","primary"),("full","bends")):
        check(np.isclose(old["rows"][y]["E"]["beta"],res["rows"][x]["E"]["beta"]),"fit replay")
    g.write(__file__,dict(availability=obs,dose=res),["grain_focus"])


if __name__=="__main__":
    main()
