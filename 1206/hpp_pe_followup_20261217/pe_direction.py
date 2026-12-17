"""Is an increase between two real diaries recoverable from Q0 and a late log?

Train without microbes or lipids. Check genuinely separate households, then
use disjoint days of the late diary to avoid sharing the same outcome days.
Never call a prediction a measured change in the PE group.
"""
import pe_core as p
import pe_expanded as ex
import pe_anchored as anc
import pe_preparation as prep
import pe_records as rec
import pe_longitudinal as ln
import pe_stats as st
import serum_refit as boot
import locked_cv as cv
from inventory import PID,FAM,DAY,check
from scipy.special import expit
from scipy.stats import rankdata
import numpy as np
import pandas as pd

SEED=521027
DRAWS=1999
NAMES=("total","vegetable","cooked")
CHOICES=("late","both","survey")


def table(t,stage):
    """Equal-day averages of the full log and two alternating subsequences."""
    q=rec.da.daily(t)
    q=q.loc[q.research_stage.eq(stage)].sort_values([PID,"date"])
    out=[]
    for j in range(0,len(t),360):
        h=t.iloc[j:j+360]
        d=q.loc[q[PID].isin(h.index)]
        a=prep.events(h,d)
        hot=a.loc[prep.tag(a,"full")=="hot"]
        v=d.set_index(DAY)[["density","energy_kcal"]].copy()
        v["veg"]=1000.*a.groupby(DAY).fiber.sum().reindex(v.index,fill_value=0)/v.energy_kcal
        mass=hot.groupby(DAY).weight_g.sum().reindex(v.index,fill_value=0.)
        bad=hot.loc[~hot.weight_g.between(0,2400)].groupby(DAY).size().reindex(v.index,fill_value=0)
        v["weight"]=mass.where(bad.eq(0))
        v=v[["density","veg","weight"]].reset_index()
        parity=v.groupby(PID).cumcount()%2
        waves=[]
        for sel in (parity>=0,parity==0,parity==1):
            g=v.loc[sel].groupby(PID)[["density","veg","weight"]]
            w=g.mean().where(g.count().eq(g.size(),axis=0))
            waves.append(w.reindex(h.index).to_numpy(float))
        out.append(np.stack(waves,axis=2))
    values=np.concatenate(out)
    n=q.groupby(PID).size().reindex(t.index).to_numpy()
    check(np.isfinite(n).all() and np.min(n)>=3,"diary days")
    u=values[:,:,0]
    a,b=(n+1)//2,n//2
    check(np.allclose(u,(values[:,:,1]*a[:,None]+values[:,:,2]*b[:,None])/n[:,None],
        equal_nan=True),"all diary days used exactly once")
    return values,n


def cohort(t,q,groups,paired=True):
    b,days=table(t,p.co.AWAY)
    a=table(t,p.co.FIRST)[0][:,:,0] if paired else None
    raw=np.log1p(p.co.quantities(q).to_numpy(float))
    h=q[p.co.STABLE]
    check(t.index.equals(q.index) and h.isin([0,1,2]).all(),"same forms")
    d=h.ne(0).to_numpy(float)
    x=np.c_[(t.age_calendar_years-50.)/10.,t.sex_code,d,raw]
    ok=(np.isfinite(raw).sum(1)>=p.co.MIN_FOODS)&np.isfinite(b).all((1,2))
    if paired:
        ok&=np.isfinite(a).all(1)
    idx=np.flatnonzero(ok)
    v=dict(x=x[idx],d=d[idx],g=p.groups(np.asarray(groups)[idx]),b=b[idx],days=days[idx])
    if paired:
        v["a"]=a[idx]
    return v,idx


def data(r,independent=True):
    t,q,g,*_=ln.paired()
    _,early,_=ln.history(t,q)
    fam=r.parts[5].loc[t.index]
    train,_=cohort(t.loc[early],q.loc[early],fam.loc[early])
    check(len(train["d"])==549 and train["d"].sum()==225,"paired calibration")
    h=rec.summaries(r.t,rec.da.daily(r.t))
    use=h.density.notna()
    v=r.t.loc[use]
    target,ii=cohort(v,v,v[FAM],False)
    ids=np.flatnonzero(use)[ii]
    check(len(ids)==84 and target["d"].sum()==41 and np.allclose(
        h.iloc[ids].density,target["b"][:,0,0]),"PE diaries")
    check(not set(fam)&set(v[FAM]),"no serum calibration overlap")
    test=None
    if independent:
        host,q0,q1,p0,p1=ex.pool()
        mask=ex.subsets(q0,q1,p0,p1)["past_strict"]&~host[FAM].isin(fam)
        external=host.loc[mask].copy()
        external["gut_date"]=pd.NaT
        check(not set(external[FAM])&(set(fam)|set(v[FAM])),"third household sample")
        test,idx=cohort(external,q0.loc[mask],external[FAM])
        check(np.allclose(test["a"][:,0],p0.loc[mask].iloc[idx].fiber) and
              np.allclose(test["b"][:,0,0],p1.loc[mask].iloc[idx].fiber),"validation diaries")
    return train,test,target,ids


def subset(v,i):
    return {k:a[i] for k,a in v.items()}


def features(v,j,which,part):
    late=v["b"][:,j,part]
    cols=v["x"] if which!="late" else v["x"][:,:3]
    if which!="survey":
        cols=np.c_[cols,late,np.log1p(late),late==0]
    return cols


def design(x,y):
    med=np.nanmedian(x,axis=0)
    def fill(w):
        return np.where(np.isfinite(w),w,med)
    u=fill(x)
    def matrix(a):
        return np.c_[np.ones(len(a)),(fill(a)-u.mean(0))/np.maximum(1.e-7,u.std(0))]
    return matrix(x),matrix(y)


def logistic(a,delta,h):
    # Fixed ridge penalty on non-intercept columns.
    b=np.zeros(a.shape[1])
    for _ in range(40):
        u=expit(a@b)
        v=(a.T*(u*(1.-u)))@a+h
        step=np.linalg.solve(v,a.T@(u-delta)+h@b)
        b-=step
        if np.max(abs(step))<1.e-8:
            break
    check(np.max(abs(step))<1.e-6,"logistic fit")
    return b


def fit(train,test,j,which,parts=(0,0),direction=True):
    src,dst=parts
    a,b=design(features(train,j,which,src),features(test,j,which,src))
    h=np.diag([0.]+[5.]*(a.shape[1]-1))
    first=train["a"][:,j]
    pred=np.maximum(0.,b@np.linalg.solve(a.T@a+h,a.T@first))
    if not direction:
        return pred
    inc=train["b"][:,j,dst]>first
    y=expit(b@logistic(a,inc.astype(float),h))
    # With the same diary, zero at the end cannot be an increase.
    if src==dst and which!="survey":
        y=np.where(test["b"][:,j,src]==0,0.,y)
    return np.c_[pred,y]


def auc(y,score):
    x=rankdata(score)
    n=int(y.sum())
    return float((x[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))


def assess(s,t=None):
    # For split days, the predictor and reference outcome never share a later day.
    rows={}
    for label,parts in (("same",(0,0)),("odd_even",(1,2)),("even_odd",(2,1))):
        def choose(a):
            return subset(a,a["days"]>=6) if label!="same" else a
        u=choose(s)
        v=choose(t) if t is not None else u
        fold=cv.folds(p.groups(u["g"]),SEED)
        if min(len(u["g"]),len(v["g"]))<50:
            continue
        for j,name in enumerate(NAMES):
            early=v["a"][:,j]
            change=v["b"][:,j,parts[1]]-early
            truth=change>0
            if min(truth.sum(),(~truth).sum())<10:
                continue
            for model in CHOICES:
                if t is None:
                    pred=np.empty((len(early),2))
                    for f in range(cv.FOLDS):
                        tr=fold!=f
                        check(not set(u["g"][tr])&set(u["g"][~tr]),"family folds")
                        pred[~tr]=fit(subset(u,tr),subset(u,~tr),j,model,parts)
                else:
                    pred=fit(u,v,j,model,parts)
                first,score=pred.T
                # Survey-only predicts baseline but the estimated amount of
                # change always uses the observed late window for subtraction.
                shift=v["b"][:,j,parts[0]]-first
                item=dict(n=len(early),nf=int(len(np.unique(v["g"]))),
                    early=float(np.corrcoef(first,early)[0,1]),change=float(np.corrcoef(shift,change)[0,1]),
                    actual=float(truth.mean()),estimated=float(score.mean()),auc=auc(truth,score),
                    brier=float(np.mean((score-truth)**2)),constant=float(truth.var()),
                    rmse=float(np.sqrt(np.mean((change-shift)**2))))
                rows[label+"."+name+"."+model]=item
    return rows


def transport(train,test,target,rng=None):
    def take(a):
        i,=boot.indices([a["g"]],rng)
        return subset(a,i)
    s,v,t=map(take,(train,test,target))
    out={}
    for j,name in enumerate(NAMES):
        def summarize(w):
            base,pr=fit(s,w,j,"both").T
            return anc.group(np.c_[w["b"][:,j,0]-base,pr],w["d"])
        measured=v["b"][:,j,0]-v["a"][:,j]
        bias=summarize(v)-anc.group(np.c_[measured,measured>0],v["d"])
        obs=summarize(t)
        for kind,value in (("predicted",obs),("adjusted",obs-bias)):
            for i,side in enumerate(("no","yes","gap")):
                for k,stat in enumerate(("mean","increase")):
                    out[".".join((name,kind,side,stat))]=float(value[i,k])
    return out


def main():
    p.prepare()
    p.result("pe_anchored")
    p.result("pe_expanded")
    s,v,t,_=data(p.cohort())
    sizes=[]
    for w in (s,v,t):
        n=int(w["d"].sum())
        check(min(n,len(w["g"])-n)>=20,"group support")
        sizes.append([len(w["g"]),int(w["g"].max()+1),n])
    print("SIZES",sizes,flush=True)
    checks={"fold":assess(s),"external":assess(s,v)}
    for k,rows in checks.items():
        for key,x in rows.items():
            print("ACCURACY",k,key,x["n"],p.nums(*[x[z] for z in
                ("early","change","actual","estimated","auc","brier","constant","rmse")]),flush=True)
    point=transport(s,v,t)
    keys=list(point)
    mat=np.empty((DRAWS,len(keys)))
    for i in range(DRAWS):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,i]))
        r=transport(s,v,t,rng)
        mat[i]=[r[k] for k in keys]
    rows=st.summarize(mat,np.array(list(point.values())),keys)
    for k,w in rows.items():
        print("DIRECTION",k,p.nums(w["beta"],*w["ci"],*w["sim"]))
    p.write(__file__,dict(meta=sizes,checks=checks,rows=rows,draws=DRAWS,seed=SEED),
            ["pe_anchored","pe_expanded"])


if __name__=="__main__":
    main()
