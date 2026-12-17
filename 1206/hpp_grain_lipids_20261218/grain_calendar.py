"""Disentangle calendar, season, coverage and incomplete serum pairing.

Use identical scales for every comparison within a candidate. Availability
weights are based on held-out-family logistic fits using factors observed
in everyone. Weighted coefficients are descriptive sensitivity estimates.
Do not treat a calendar effect as proof of an instrument batch effect.
"""
import gbase as g
import gassay as u
import gserum as a
import gproxy as z
import gresample as r
import gabsence as miss
import grain_calibrated as cal
import grain_specificity as spec
from gbase import p,check
import numpy as np

CASES=tuple(case for case in spec.CASES if case[1] not in ("coenzyme_q10","fa_18:1"))


def fit(c,x,m,y,h):
    t=x[:,None]*m
    z=np.c_[c,x,m]
    q=p.orthogonal(z)
    term=t-q@(q.T@t)
    b,inf,loo=r.delete(z,t,y,h)
    out={}
    for j,code in enumerate(g.SPECIES):
        k=1-j
        u=term[:,j]-term[:,k]*(term[:,j]@term[:,k])/(term[:,k]@term[:,k])
        w=p.st.interval(b[j],inf[:,j])
        w.update(residual=float(u@u),top=float((u*u).max()/(u@u)),
                 span=[float(loo[:,j].min()),float(loo[:,j].max())])
        out[code]=w
    return out


def calendar(t):
    a0=spec.season(t)
    return {"none":a0[:,:0],"trend":a0[:,[0,3]],"season":a0[:,[1,2,4,5]],
            "early":a0[:,:3],"follow":a0[:,3:],"early_season":a0[:,1:3],
            "follow_season":a0[:,4:],"calendar":a0}


def weighted(c,x,m,y,h,ok,dates):
    z=a.exposure(x,np.unique(x).size==2)
    markers=p.io.dosage(m)
    q=np.c_[c,z,markers,z[:,None]*markers,dates]
    prob=miss.propensity(q,ok.astype(float),h)
    w=1/prob[ok]
    response=p.scaled(y[ok])
    x1=a.exposure(x[ok],np.unique(x).size==2)
    m1=p.io.dosage(m[ok])
    terms=x1[:,None]*m1
    pre=np.c_[c[ok],x1,m1,response[:,0]]
    estimates={}
    for k,design in (("base",pre),("time",np.c_[pre,dates[ok]])):
        estimates[k]=miss.fit(design,terms,response[:,1],w).tolist()
    return dict(ess=float(w.sum()**2/(w@w)),top=float(w.max()),estimates=estimates)


def main():
    g.prepare()
    old=g.result("grain_specificity")
    prior=g.result("grain_validate")
    v=a.inputs()
    t,q,h,c,obs=z.donor()
    check(not set(t[g.FAM])&set(v["family"]),"holdout")
    v["x"]=v["x"].join(cal.learn(q,h,obs,v["t"],prior["info"]))
    vals,_=u.stored(v,u.fields())
    std=spec.standard(vals)
    observed=np.isfinite(np.stack(list(vals.values()),axis=2)).sum(2)
    time=calendar(v["t"])
    rows={}
    for key,k,j in CASES:
        name=key+"|"+k
        y=std[k]
        xraw=v["x"][key].to_numpy(float)
        valid=np.isfinite(xraw)
        ok=valid&np.isfinite(y).all(1)
        x=a.exposure(xraw[ok],key in a.CHOICES)
        m=p.io.dosage(v["logs"][ok])
        h=p.groups(v["family"][ok])
        q=np.c_[v["c"][ok],y[ok,0]]
        before=v["basic"][ok]
        c=np.c_[before,y[ok,0]]
        dates=time["calendar"]
        models={}
        for label,w in {**time,"coverage":observed,"full":np.c_[dates,observed]}.items():
            ctl=np.c_[q,w[ok]]
            models[label]=fit(ctl,x,m,y[ok,1],h)
        models["basic_calendar"]=fit(np.c_[c,dates[ok]],x,m,y[ok,1],h)
        for label,orig in [("none","target"),("calendar","calendar"),("full","both")]:
            check(np.isclose(models[label][j]["beta"],old[name]["rows"][orig][j]["beta"]),"calendar anchor")
        ipw=weighted(v["c"][valid],xraw[valid],v["logs"][valid],y[valid],
                     p.groups(v["family"][valid]),ok[valid],dates[valid])
        rows[name]=dict(models=models,weights=ipw,n=int(ok.sum()),marker=j)
        ix=g.SPECIES.index(j)
        print("WEIGHT",name,j,ok.sum(),g.show(ipw["ess"],ipw["top"],*[w[ix] for w in ipw["estimates"].values()]))
        for label,w in models.items():
            r0=w[j]
            if k.startswith("cer") or label in ("trend","season","calendar","full"):
                print("DATE",name,label,g.show(r0["beta"],*r0["ci"],r0["p"],
                      r0["residual"]/models["none"][j]["residual"],r0["top"],*r0["span"]))
    g.write(__file__,rows,["grain_specificity","grain_validate"])


if __name__=="__main__":
    main()
