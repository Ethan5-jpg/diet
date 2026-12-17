"""Stress tests for the ceramide interaction selected by the maximum score.

Cover all available later samples and compare availability indicators, both
time points, trimmed abundances, direct reports and predicted grain fiber.
Keep the selection fixed in all leave-household-out predictive diagnostics.
"""
import gbase as g
import gassay as u
import gserum as a
import gfocal as f
import grobust as r
import gproxy as z
import grain_calibrated as cal
import gmed as med
from gbase import p,check
import numpy as np

LIPID="cer_d18:1/c26:0"
MAIN="proxy_allgrain"
REPORTS=(MAIN,"bread","proxy_bread","proxy_allbread","proxy_nonpotato_minus_veg",
         "proxy_grain_minus_veg","proxy_granola","granola","cereal","whole","white")


def diagnostic(v,key,y):
    x=v["x"][key].to_numpy(float)
    valid=np.isfinite(x)
    both=valid&np.isfinite(y).all(1)
    pre=valid&np.isfinite(y[:,0])
    later=valid&np.isfinite(y[:,1])
    avail={k:g.count(w) for k,w in dict(pre=pre,later=later,both=both,late_only=later&~pre,
          early_only=pre&~later).items()}
    rows={}
    for label,mask,response in [("all_pre",pre,y[:,0]),("all_late",later,y[:,1]),
             ("observed0",valid,pre.astype(float)),("observed1",valid,later.astype(float)),
             ("paired",valid,both.astype(float)),("fresh",later&~pre,y[:,1])]:
        if mask.sum()<40 or response[mask].std()<1.e-9:
            continue
        if (label.startswith("observed") or label=="paired") and min(response[mask].sum(),
               mask.sum()-response[mask].sum())<10:
            continue
        c=v["c" if mask.sum()>=60 else "basic"][mask]
        h=p.groups(v["family"][mask])
        q=p.io.dosage(x[mask])
        m=p.io.dosage(v["logs"][mask])
        t=p.zscore(response[mask]) if "all" in label or label=="fresh" else response[mask]
        rows[label]=f.fit(c,q,m,h,t)
        if label=="all_late" and np.sum(later&~pre)>=10:
            low=np.where(pre[mask],y[mask,0]-np.nanmean(y[mask,0]),0.)
            rows["flag"]=f.fit(np.c_[c,pre[mask],low],q,m,h,t)
    return avail,rows


def details(v,key,y,late):
    c,x,m,h,response=a.model_input(v,key,y)
    low,hi=response.T
    z=np.c_[c,low]
    ok=np.isfinite(y).all(1)&v["x"][key].notna().to_numpy()
    v0=v["x"][key].to_numpy(float)[ok]
    m0=v["logs"][ok]
    t=v["t"].loc[ok]
    brom=p.io.dosage(np.log1p(v["ab"][ok,p.panel_indices(v["taxa"])[0]]/.0001))
    date=np.c_[t.cover0,t.cover1,(t.y1-t.gut_date).dt.days,(t.gut_date-t.y0).dt.days]
    history=t[p.co.STABLE].isin([1,2]).to_numpy(float)
    sex=v["basic"][ok,3]
    age=v["basic"][ok,1]
    cov=np.c_[age,sex,low]
    models={}
    for label,ctl,xx,mm,resp in [
         ("primary",z,x,m,hi),("pre",c,x,m,low),("post",c,x,m,hi),("delta",c,x,m,hi-low),
         ("basic",np.c_[v["basic"][ok],low],x,m,hi),("date",np.c_[z,date],x,m,hi),
         ("bromii",np.c_[z,brom,brom*x],x,m,hi),
         ("past",np.c_[z,history,history*x,history[:,None]*m],x,m,hi),
         ("rankout",np.c_[c,f.rank(y[ok])[:,0]],x,m,f.rank(y[ok])[:,1]),
         ("rankgut",z,x,f.rank(m0),hi),("clr",z,x,p.io.dosage(f.clr(v)[ok]),hi),
         ("polynomial",np.c_[z,x*x,m*m],x,m,hi),
         ("cross",np.c_[z,x[:,None]*cov,m[:,0,None]*cov,m[:,1,None]*cov],x,m,hi)]:
        models[label]=f.fit(ctl,xx,mm,h,resp)
    post=late[ok]
    match=np.isfinite(post).all(1)
    for tag,idx in [("no_rx",t.rx_lipids.eq(0).to_numpy()),("match",match),("late",match),
                    ("B_positive",m0[:,1]>0)]:
        if idx.sum()>=48:
            mm=p.io.dosage(post[idx]) if tag=="late" else m[idx]
            models[tag]=f.fit(z[idx],x[idx],mm,p.groups(h[idx]),hi[idx])
    loss=r.held(np.c_[c,y[ok,0]],v0,m0,h,y[ok,1],False)
    leave=r.leave_pairs(z,x,m,h,hi)
    support=r.support(z,x,m[:,::-1],h,hi,False)
    paths=med.bootstrap(c,v0,m0,y[ok],h,894831,4999)
    avail,cohort=diagnostic(v,key,y)
    models.update(cohort)
    return dict(models=models,loss=loss,leave=leave,support=support,paths=paths,avail=avail)


def main():
    g.prepare()
    old=g.result("grain_sets")["results"]["interaction"]["singles"]
    prior=g.result("grain_validate")
    calrows=g.result("grain_calibrated")["grid"]["stored"]["rows"]
    check(MAIN+"|"+LIPID+"|B" in old,"screened lipid")
    v=a.inputs()
    t,q,h,c,obs=z.donor()
    check(not set(t[g.FAM])&set(v["family"]),"panel holdout")
    v["x"]=v["x"].join(cal.learn(q,h,obs,v["t"],prior["info"]))
    y=u.readings(v["t"],[LIPID])[LIPID]
    late=f.late(v)
    tests={}
    for key in REPORTS:
        params=a.model_input(v,key,y)
        if params is None:
            continue
        c,x,m,h,ys=params
        row=f.fit(np.c_[c,ys[:,0]],x,m,h,ys[:,1])
        tests[key]=row
        if key.startswith("proxy"):
            vals=calrows[key+"|"+LIPID]["taxa"]
            check(all(np.isclose(row[k]["beta"],vals[k]["modify"]["beta"]) for k in g.SPECIES),
                  "calibrated estimate")
    print("TEST",a.correct([r[k] for r in tests.values() for k in g.SPECIES],len(REPORTS)*2))
    for key,row in tests.items():
        print("FORM",key,row["n"],g.show(*[row[k][b] for k in ("E","B","difference")
              for b in ("beta","p")],row["B"]["holm"]))
    out={}
    for key in (MAIN,"bread"):
        info=details(v,key,y,late)
        out[key]=info
        print("COVER",key,info["avail"],info["leave"],flush=True)
        for tag,row in info["models"].items():
            v0=row["B"]
            print("CER",key,tag,row["n"],g.show(v0["beta"],*v0["ci"],v0["p"],v0["low"],v0["high"]))
        for tag,v0 in info["loss"].items():
            print("LOSS",key,tag,g.show(v0["gain"],v0["mae_gain"],v0["improved"],v0["nf"]))
        for tag in g.SPECIES:
            w=info["paths"]["results"]
            print("BOOT",key,tag,*[med.contrast(w[tag+"."+k]) for k in ("ab","interaction","index")])
    g.write(__file__,dict(results=out,tests=tests),["grain_sets","grain_validate","grain_calibrated"])


if __name__=="__main__":
    main()
