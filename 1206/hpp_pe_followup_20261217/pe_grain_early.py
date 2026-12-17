"""Pre-blood food questionnaire to early source composition and subsequent PE.

Learn real food source densities strictly in separate households with their
diary after initial blood and before first stool. No biomarker, demographic
or history term is used for prediction. Test the calibration against actual
pre-stool intake in different households and fit PE models using Q0 alone.
All fits and scaling are repeated for each household resample.
"""
import pe_core as p
import pe_reference as ref
import pe_calibration as cal
import pe_records as rec
import pe_grains as gr
import pe_stats as st
import pe_lipids as lip
import pe_direction as dr
import pe_transport as tr
import pe_grain_checks as gc
import serum_refit as boot
import numpy as np
from inventory import FAM,check

SEED=542797
DRAWS=1999


def features(a):
    u=p.ex.predictors(a).to_numpy(float)
    check(np.allclose(u[:,:6],np.log1p(p.co.quantities(a).to_numpy(float)),equal_nan=True),"foods")
    return u


def get(r,validation=True):
    v=ref.panel(r)
    keep=cal.independent(r,v)&v.question.lt(v.y0)
    lead=(v.gut_date-v.question).dt.days
    a=v.loc[keep&lead.between(1,p.co.PRE_DAYS)&v.nfood.ge(p.co.MIN_FOODS)]
    check(len(a)==816 and not set(a[FAM])&set(r.t[FAM]),"training sample")
    days=rec.da.daily(a)
    x=gr.three(gr.partition(a,days.loc[ref.eligible(a,days)],a.log_density.to_numpy(float))[0])
    check(np.allclose(x[:,0],a.log_fiber),"real early vegetables")
    d=a.changed.to_numpy(float)
    s=dict(q=features(a),x=x,d=d,g=p.groups(a[FAM]),m=a[list(tr.MARKERS)].to_numpy(float),
           c=tr.covariates(a,a.PE.to_numpy(float),d))
    m=r.raw[r.sel]
    y=lip.panels(r)
    common=tr.covariates(r.t,y["PE"][:,0],r.d)
    t=dict(q=features(r.t),d=r.d,g=r.g,m=np.log1p(np.c_[m.sum(1),m]/.0001),c=r.c,
           common=common,y=y["PE"],y36=y["pe_36:3"])
    check(np.isfinite(t["y36"]).all(1).sum()>=124,"paired endpoints")
    if not validation:
        return s,t
    b,q,g,*_=gr.ln.paired()
    _,early,_=gr.ln.history(b,q)
    ok=early&(p.co.quantities(q).notna().sum(1).to_numpy()>=p.co.MIN_FOODS)
    b=b.loc[ok]
    check(not set(r.parts[5].loc[b.index])&(set(a[FAM])|set(r.t[FAM])),"third sample")
    w=rec.da.daily(b)
    value=gr.three(gr.partition(b,w.loc[w.research_stage.eq(p.co.FIRST)],b.fiber.to_numpy(float))[0])
    return s,t,dict(q=features(q.loc[ok]),x=value,g=p.groups(g[ok]))


def learn(s,t):
    a,b=dr.design(s["q"],t["q"])
    h=np.diag([0.]+[5.]*(a.shape[1]-1))
    return b@np.linalg.solve(a.T@a+h,a.T@s["x"])


def rotate(v):
    veg,grain,other=v.T
    return np.c_[(grain-veg)/2,grain+veg,other]


def check_fit(truth,pred):
    u,v=[np.c_[a[:,:2],rotate(a),a.sum(1)] for a in (truth,pred)]
    rows={}
    for k,x,y in zip(("veg","grain","tilt","pair","rest","total"),u.T,v.T,strict=True):
        rows[k]=dict(n=len(y),r=float(np.corrcoef(x,y)[0,1]),sd=float(x.std(ddof=1)),
                     predsd=float(y.std(ddof=1)),q2=float(1-np.mean((x-y)**2)/x.var()))
    return rows


def validate(s,t,v):
    fold=tr.cv.folds(s["g"],SEED)
    guess=np.zeros_like(s["x"])
    for j in range(tr.cv.FOLDS):
        guess[fold==j]=learn(tr.select(s,fold!=j),tr.select(s,fold==j))
    a=check_fit(s["x"],guess)
    b=check_fit(v["x"],learn(s,v))
    x=learn(s,t)
    z=rotate(x)
    summary=dict(sd=z.std(0,ddof=1).tolist(),q=np.quantile(z[:,0],[.1,.5,.9]).tolist(),
                 corr=np.corrcoef(z.T).tolist(),nf=int(v["g"].max()+1))
    return dict(fold=a,external=b,target=summary)


def evaluate(s,t,rng=None):
    i,=boot.indices([s["g"]],rng)
    j,=boot.indices([t["g"]],rng)
    a,b=tr.select(s,i),tr.select(t,j)
    all_x=learn(a,b)
    # For the first model, change the contrast at fixed combined and other
    # fiber. The reduced model varies the predicted half difference alone.
    out={}
    for label,key in (("PE","y"),("363","y36")):
        ok=np.isfinite(b[key]).all(1)
        pair=p.scaled(b[key][ok])
        src=all_x[ok]
        rot=rotate(src)
        d=b["d"][ok]
        z=p.io.dosage(b["m"][ok])
        for phase in ("change","conditioned"):
            c=p.precov(b["c"][ok],d,pair,phase)
            y=p.series(pair)[phase]
            for k in (0,2,3):
                axis=tr.MARKERS[k]
                tag=".".join((label,phase,axis))
                out[tag+".fixed"]=gc.estimate(c,src,z[:,k],d,y)
                v=np.c_[c,z[:,k],z[:,k]*d,rot[:,0],rot[:,0]*d,z[:,k]*rot[:,0],d]
                r=st.residual(v,np.c_[rot[:,0]*z[:,k]*d,y])
                out[tag+".alone"]=float((r[:,0]@r[:,1])/(r[:,0]@r[:,0]))
    return out


def main():
    p.prepare()
    p.result("pe_grain_serum")
    p.result("pe_grains")
    p.result("pe_transport")
    s,t,v=get(p.cohort())
    meta=validate(s,t,v)
    for tag in ("fold","external"):
        for key,a in meta[tag].items():
            print("FIT",tag,key,a["n"],p.nums(a["r"],a["q2"],a["sd"],a["predsd"]))
    meta["target"]["n36"]=int(np.isfinite(t["y36"]).all(1).sum())
    print("TARGET",meta["target"],flush=True)
    obs=evaluate(s,t)
    keys=list(obs)
    mat=np.empty((DRAWS,len(keys)))
    for i in range(DRAWS):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,i]))
        w=evaluate(s,t,rng)
        mat[i]=[w[k] for k in keys]
    rows=st.summarize(mat,np.array(list(obs.values())),keys)
    for key,v in rows.items():
        print("SURVEY",key,p.nums(v["beta"],*v["ci"],*v["sim"]))
    p.write(__file__,dict(checks=meta,rows=rows,draws=DRAWS,seed=SEED),
            ["pe_grain_serum","pe_grains","pe_transport"])


if __name__=="__main__":
    main()
