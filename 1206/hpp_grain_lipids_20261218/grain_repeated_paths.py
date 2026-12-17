"""Time-order probes for the indirect products in people with two stools.

X, L (early blood), M0, Y (late blood), M1 must be strictly ordered.
The M1 product is an after-outcome comparator only. The cross-lag check
compares partial correlations in both directions with the same covariates
and both baseline taxa in the model. Different time gaps and measurement
errors preclude interpreting this as a test of causal direction.
Intervals are post-screen and conditional on the existing diet calibration.
"""
import gbase as g
import gserum as a
import gmed as med
import gproxy as z
import gassay as u
import gfocal as f
import grain_calibrated as cal
from gbase import p,check
import numpy as np

SEED=881316
DRAWS=4999
TARGETS={k:med.TARGETS[k] for k in ("whole","behenic","oat","pcether")}
EXTRA={"cereal":("cereal","pc_34:4"),"breakfast":("proxy_breakfast","pc_34:4"),
       "flakes":("flakes","pc_40:8"),"grain":("proxy_allgrain","cer_d18:1/c26:0")}
METRICS=("a_early","b_early","product","a_after","b_after","post_product",
         "product_difference","r_forward","r_reverse","r_difference",
         "ab_no_interval","b_unadjusted_change","ab_change")


def correlations(pred,resp):
    # Both arrays are residualized against the common nuisance design.
    # Holding the other two early measures fixed, obtain partial r for
    # each early predictor versus each late response.
    b,_,rank,_=np.linalg.lstsq(pred,resp,rcond=1.e-10)
    if rank!=3:
        raise np.linalg.LinAlgError("baseline rank")
    e=resp-pred@b
    v=(e*e).sum(0)
    w=(np.linalg.pinv(pred,rcond=1.e-10)**2).sum(1)
    sd=np.sqrt(b**2+w[:,None]*v[None,:])
    if (sd<=1.e-10).any():
        raise np.linalg.LinAlgError("partial correlation")
    return b,b/sd


def estimate(c,x,m0,m1,y,binary,lag=8):
    if min(np.std(np.c_[x,m0,m1,y],0))<1.e-10:
        return
    if np.min(p.clipped(np.c_[m0,m1]).std(0))<1.e-10 or (not binary and p.clipped(x).std()<1.e-10):
        return
    x=a.exposure(x,binary)
    m0=p.io.dosage(m0)
    m1=p.io.dosage(m1)
    panel=np.c_[p.scaled(y),m0,m1]
    q=p.orthogonal(c)
    x0=x-q@(q.T@x)
    if x0@x0<1.e-9:
        return
    scores=x0@panel/(x0@x0)
    early,after=scores[2:4],scores[4:]
    v=panel-q@(q.T@panel)-x0[:,None]*scores
    # Same primary a and b terms as the usual within-person model.
    b,r=correlations(v[:,[0,2,3]],v[:,[1,4,5]])
    forward=r[1:,0]
    reverse=r[0,1:]
    beta=b[1:,0]
    alt=np.linalg.lstsq(v[:,[0,4,5]],v[:,1],rcond=1.e-10)
    change=np.linalg.lstsq(v[:,2:4],v[:,1]-v[:,0],rcond=1.e-10)
    if alt[2]!=3 or change[2]!=2:
        return
    other=alt[0][1:]
    post=after*other
    ab=early*beta
    # Omit the elapsed follow-up time from the X -> M0 regression.
    base=np.delete(c,lag,axis=1)
    qb=p.orthogonal(base)
    w=x-qb@(qb.T@x)
    noclock=(w@m0/(w@w))*beta
    return np.stack([early,beta,ab,after,other,post,ab-post,forward,reverse,forward-reverse,
                     noclock,change[0],early*change[0]])


def simultaneous(point,sims):
    # Simultaneous 95% limits across all candidates, organisms and the
    # three preselected diagnostics. No coverage for prior discovery.
    use=[METRICS.index(k) for k in ("product","product_difference","r_difference")]
    b=point[:,use]
    x=sims[:,:,use]
    sd=x.std(0,ddof=1)
    check((sd>1.e-12).all(),"resampling variation")
    threshold=float(np.quantile(np.max(np.abs((x-b)/sd),axis=(1,2,3)),.95))
    band=np.stack([b-threshold*sd,b+threshold*sd],axis=-1)
    return threshold,{METRICS[i]:band[:,j] for j,i in enumerate(use)}


def sample(inputs,n,groups):
    def run(idx):
        out=[]
        for (c,x,m0,m1,y,binary,ok) in inputs:
            take=idx[ok[idx]]
            try:
                z0=estimate(c[take],x[take],m0[take],m1[take],y[take],binary)
            except np.linalg.LinAlgError:
                return
            if z0 is None:
                return
            out.append(z0)
        return np.stack(out)
    point=run(np.arange(n))
    check(point is not None,"paired estimates")
    rng=np.random.default_rng(SEED)
    fn=med.si.resampler(groups)
    sims=[]
    for i in range(DRAWS):
        result=run(fn(rng))
        if result is not None:
            sims.append(result)
        if (i+1)%1000==0:
            print("SYNCHRONIZED",i+1,len(sims),flush=True)
    check(len(sims)>=.98*DRAWS,"paired support")
    return point,np.stack(sims)


def main():
    g.prepare()
    old=g.result("grain_missing")["results"]
    g.result("grain_time_comparison")
    info=g.result("grain_validate")["info"]
    t,q,gid,_,obs=z.donor()
    v=a.inputs()
    check(not set(t[g.FAM])&set(v["family"]),"separate households")
    v["x"]=v["x"].join(cal.learn(q,gid,obs,v["t"],info))
    raw=u.readings(v["t"],sorted({lipid for _,lipid in EXTRA.values()}))
    t=v["t"]
    late=f.late(v)
    check(np.allclose(v["c"][:,8],(t.y1-t.gut_date).dt.days/365.25),"interval location")
    controls=v["c"]
    intervals=np.column_stack([(t.y1-t.gut_date).dt.days,(t.gut2_date-t.y0).dt.days,
                                (t.gut2_date-t.y1).dt.days]).astype(float)
    entries=[]
    out={}
    for tag,(key,lipid) in {**TARGETS,**EXTRA}.items():
        y=(v["molecules"] if tag in TARGETS else raw)[lipid]
        x=v["x"][key].to_numpy(float)
        binary=key in a.CHOICES
        ok=np.isfinite(np.c_[x,y,v["logs"],late]).all(1)
        check((intervals[ok]>0).all() and a.eligible(x[ok],binary),"ordered pair support")
        w=med.paths(controls[ok],x[ok],v["logs"][ok],y[ok],binary)
        if tag in old:
            mask=np.isfinite(np.c_[x,y]).all(1)
            full=med.paths(controls[mask],x[mask],v["logs"][mask],y[mask],binary)
            check(all(np.isclose(full[k+".ab"],old[tag]["complete"]["results"][k+".ab"]["beta"])
                      for k in g.SPECIES),"earlier product")
        entries.append((controls,x,v["logs"],late,y,binary,ok))
        out[tag]=dict(n=int(ok.sum()),nf=int(np.unique(v["family"][ok]).size),
                      intervals=np.quantile(intervals[ok],[.25,.5,.75],axis=0).tolist(),
                      expected=[w[k+".ab"] for k in g.SPECIES])
    point,sims=sample(entries,len(t),p.groups(v["family"]))
    lo,hi=np.quantile(sims,[.025,.975],axis=0)
    crit,band=simultaneous(point,sims)
    print("BANDS",len(sims),len(out)*2*len(band),g.show(crit))
    for i,(tag,v0) in enumerate(out.items()):
        check(np.allclose(point[i,METRICS.index("product")],v0.pop("expected")),"same product")
        print("TIME",tag,v0["n"],v0["nf"],g.show(*v0["intervals"][1]))
        for j,k in enumerate(g.SPECIES):
            row={name:dict(beta=float(point[i,b,j]),ci=[float(lo[i,b,j]),float(hi[i,b,j])])
                 for b,name in enumerate(METRICS)}
            for name,b0 in band.items():
                row[name]["band"]=b0[i,j].tolist()
            v0[k]=row
            print("STOOL",tag,k,*[med.contrast(row[r]) for r in
                  ("product","post_product","product_difference")],g.show(row["ab_no_interval"]["beta"]))
            print("LAG",tag,k,*[med.contrast(row[r]) for r in ("r_forward","r_reverse","r_difference")],
                  g.show(*row["r_difference"]["band"]))
    g.write(__file__,dict(rows=out,draws=DRAWS,valid=len(sims),seed=SEED,critical=crit),
            ["grain_missing","grain_time_comparison","grain_validate"])


if __name__=="__main__":
    main()
