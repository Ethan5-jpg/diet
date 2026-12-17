"""Directly contrast two bread categories in the same serum model.

The prospective type comparison uses overlapping white and wholegrain
indicators, holding weekly slices and other types fixed. The retrospective
diary comparison uses the two mutually exclusive original categories,
in g/1000 kcal with no separate rescaling. They are different contrasts.
"""
import gbase as g
import gassay as u
import gserum as a
import gproxy as z
import gresample as r
from gbase import p,check
import numpy as np

LIPIDS=("cer_d18:1/c26:0","pce_38:5","tag_52:7","fa_18:1","fa_22:0_behenic_acid")


def model(c,h,x,m,y,method,eligible,binary):
    ok=eligible&np.isfinite(x).all(1)&np.isfinite(y[:,1])&np.isfinite(c).all(1)
    if method!="all":
        ok&=np.isfinite(y[:,0])
    if ok.sum()<40 or (binary and ok.sum()<60):
        return
    t=x[ok]
    if min((t!=0).sum(0))<10 or (binary and min((t==0).sum(0))<10):
        return
    q=t-t.mean(0)
    resp=p.zscore(y[ok,1])
    w=p.io.dosage(m[ok])
    z0=np.c_[c[ok],q,w]
    if method=="paired":
        z0=np.c_[z0,p.zscore(y[ok,0])]
    if method=="delta":
        resp-=(y[ok,0]-y[ok,0].mean())/y[ok,1].std(ddof=1)
    terms=np.c_[q*w[:,0,None],q*w[:,1,None]]
    rank=np.linalg.matrix_rank(np.c_[z0,terms])
    if len(w)-rank<15 or np.linalg.matrix_rank(z0)+4!=rank:
        return
    g0=p.groups(h[ok])
    b,inf,loo=r.delete(z0,terms,resp,g0)
    out={}
    for j,k in enumerate(g.SPECIES):
        i=2*j
        v=p.st.interval(b[i]-b[i+1],inf[:,i]-inf[:,i+1])
        v["leave"]=[float(np.min(loo[:,i]-loo[:,i+1])),float(np.max(loo[:,i]-loo[:,i+1]))]
        out[k]=dict(first=p.st.interval(b[i],inf[:,i]),second=p.st.interval(b[i+1],inf[:,i+1]),diff=v)
    return dict(n=len(w),nf=int(g0.max()+1),rank=int(rank),rows=out)


def main():
    g.prepare()
    prev=g.result("grain_diary_check")
    v=a.inputs()
    sample,obs,info=z.cohort_late(v)
    check(info==prev["timing"],"late sample")
    idx=v["t"].index.get_indexer(sample.index)
    q=g.rec.summaries(sample,g.rec.da.daily(sample))
    late=np.c_[v["basic"][idx],np.log(q.kcal),q.days,(q.start-sample.y1).dt.days]
    actual=obs[["bread","wholebread"]].to_numpy(float)
    survey=v["x"][["white","whole"]].to_numpy(float)
    cov=v["x"][["bread","brown","other"]].to_numpy(float)
    weekly=p.io.dosage(cov[:,0])
    controls=np.c_[v["c"],cov,weekly[:,None]*p.io.dosage(v["logs"])]
    values=u.readings(v["t"],LIPIDS)
    rows={}
    for name,y in values.items():
        for tag,ctl,x,m,fam,response,binary in [
                ("survey",controls,survey,v["logs"],v["family"],y,True),
                ("late",late,actual,v["logs"][idx],v["family"][idx],y[idx],False),
                ("capped",late,p.clipped(actual),v["logs"][idx],v["family"][idx],y[idx],False),
                ("presence",late,(actual>0).astype(float),v["logs"][idx],v["family"][idx],y[idx],True)]:
            for method in ("paired","delta","all"):
                q0=model(ctl,fam,x,m,response,method,np.ones(len(x),bool),binary)
                if q0:
                    rows[name+"|"+tag+"|"+method]=q0
    for label in ("diff","first","second"):
        tests=[w[label] for r0 in rows.values() for w in r0["rows"].values()]
        print("FAMILY",label,a.correct(tests,len(LIPIDS)*4*3*2))
    for tag,record in rows.items():
        for species,v0 in record["rows"].items():
            if (tag.startswith(LIPIDS[0]) and species=="B") or ("|paired" in tag and
                     ("survey" in tag or "late" in tag)) or v0["diff"]["p"]<.05:
                t=v0["diff"]
                print("BREAD",tag,species,record["n"],g.show(v0["first"]["beta"],v0["second"]["beta"],
                      t["beta"],*t["ci"],t["p"],t["holm"],*t["leave"]))
    g.write(__file__,rows,["grain_diary_check"])


if __name__=="__main__":
    main()
