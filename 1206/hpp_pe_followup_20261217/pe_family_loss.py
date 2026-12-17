"""Refitted household-deletion assessment with small, fixed linear models.

Use no fitted preprocessing on exposures and no ridge tuning. The grouped
PRESS identity predicts from every other household. Rerun *all* predictions
after excluding each household from both training and evaluation. Compare
with a simple age/sex/elapsed-time/history benchmark and with a prevalue
benchmark for follow-up. Attribution measures loss, not biological shares.
"""
import pe_core as p
import pe_panel_cv as panel
import pe_shares as shares
import numpy as np
from scipy.stats import t
from inventory import check


def blocks(g):
    counts=np.bincount(g)
    multi=[np.flatnonzero(g==j) for j in np.flatnonzero(counts>1)]
    return counts[g],multi


def errors(a,y,groups):
    # QR makes the projection invariant to changes in column units.
    q,r=np.linalg.qr(a,mode="reduced")
    check(np.linalg.matrix_rank(r)==a.shape[1],"full rank predictor")
    e=y-q@(q.T@y)
    h=1.-(q*q).sum(1)
    check(h.min()>1.e-8,"single-observation leverage")
    u=e/h
    for i in groups[1]:
        b=np.eye(len(i))-q[i]@q[i].T
        check(np.linalg.eigvalsh(b).min()>1.e-8,"household leverage")
        u[i]=np.linalg.solve(b,e[i])
    return u


def loss(c,x,d,z,g,y,weighted=False):
    b=blocks(g)
    wt=1./b[0] if weighted else np.ones(len(y))
    def score(a):
        return float(wt@(errors(a,y,b)**2))
    # All controls include an intercept, history and optionally prior lipid.
    low=np.c_[c,x,d*x]
    bench=score(c)
    ref=score(c[:,:1])
    result={"benchmark":bench,"mean":ref,"diet":score(low)}
    terms=(x*d)[:,None]*z
    for j,name in enumerate(panel.PANELS):
        m=z[:,j]
        a=np.c_[low,m,m*x,m*d]
        result[name+".low"]=score(a)
        result[name]=score(np.c_[a,terms[:,j]])
    # Distinct microbial terms with a common set of all pairwise interactions.
    m=z[:,:3]
    a=np.c_[low,m,x[:,None]*m,d[:,None]*m]
    s={k:score(np.c_[a,terms[:,[j for j in range(3) if k&(1<<j)]]]) for k in range(8)}
    contribution=shares.allocate({k:100*(1-v/s[0]) for k,v in s.items()})
    result.update(parallel=s[7],**{"parallel.low":s[0]})
    out={}
    def gain(k,i,j):
        out[k]=float(100*(1-result[i]/result[j]))
    gain("benchmark.mean","benchmark","mean")
    for key in (*panel.PANELS,"parallel"):
        for ref in ("mean","benchmark","diet",key+".low"):
            gain(key+"."+ref.split(".")[-1],key,ref)
        if key!="T":
            gain("T.vs."+key,"T",key)
    check(np.isclose(contribution.sum(),out["parallel.low"]),"loss allocation")
    for k,v in zip(panel.PANELS[:3],contribution,strict=True):
        out[k+".share"]=float(v)
    for i,j in ((2,0),(2,1),(1,0)):
        out[panel.PANELS[i]+"_minus_"+panel.PANELS[j]]=float(contribution[i]-contribution[j])
    return out


def estimate(c,x,d,z,g,y):
    point=loss(c,x,d,z,g,y)
    equal=loss(c,x,d,z,g,y,True)
    nf=int(g.max()+1)
    remove=[]
    for j in range(nf):
        keep=g!=j
        remove.append(loss(c[keep],x[keep],d[keep],z[keep],g[keep],y[keep]))
    rows={}
    for k,a in point.items():
        dvals=np.array([u[k] for u in remove])
        se=float(dvals.std()*np.sqrt(nf-1))
        half=t.ppf(.975,nf-1)*se
        rows[k]=dict(beta=a,ci=[a-half,a+half],equal=equal[k],
                     sensitivity=[float(dvals.min()),float(dvals.max())])
    shares=np.array([[s[k+".share"] for k in panel.PANELS[:3]] for s in remove])
    return dict(rows=rows,first=np.bincount(shares.argmax(1),minlength=3).tolist())


def main():
    p.prepare()
    p.result("pe_panel_cv")
    p.result("pe_shares")
    r=p.cohort()
    _,x,d,z,g,targets=panel.inputs(r)
    ok=np.isfinite(panel.ck.codes(r.t)[panel.ck.COOK])
    v=r.t.loc[ok]
    check(len(v)==124 and len(np.unique(g))==119,"exact families")
    # Elapsed time spans the two serum measurements.
    c=np.c_[np.ones(len(x)),(v.age_calendar_years-50.)/10.,v.sex_code,
            (v.y1-v.y0).dt.days/365.25,d].astype(float)
    results={}
    for name,pair in targets.items():
        for phase in ("change","conditioned"):
            key=name+"."+phase
            a=p.precov(c,d,pair,phase)
            y=p.series(pair)[phase]
            fit=estimate(a,x,d,z,g,y)
            results[key]=fit
            print("FIRST",key,fit["first"],flush=True)
            for k,u in fit["rows"].items():
                if k.endswith((".low",".share")) or k in ("T.mean","benchmark.mean",
                    "T.benchmark","T.diet","T.vs.RE","T.vs.E","E_minus_R","E_minus_B"):
                    print("PRESS",key,k,p.nums(u["beta"],*u["ci"],u["equal"],*u["sensitivity"]))
    p.write(__file__,dict(results=results,n=len(g),nf=int(g.max()+1)),["pe_panel_cv","pe_shares"])


if __name__=="__main__":
    main()
