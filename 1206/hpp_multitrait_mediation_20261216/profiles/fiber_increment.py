"""Can earlier serum, CGM or gut information help forecast a later DXA?

Use the same people and features available by the first stool. Earlier
assays are predictors, not subsequent endpoints. The three directions come
from families with no eligible follow-up. Fit outcome models in discovery
only. The paired bootstrap is conditional on frozen training models.
    python -B profiles/fiber_increment.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_anchor as a
import fiber_forward as f
import fiber_partition as p
import forecast as fc
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from paths import clipped, grouped
from scores import confounders

OUT=WORK/"fiber_increment"
OUTCOMES=("log_ratio","log_size")
PANELS=("later","paired")
B=19999
SEED=381001
PENALTY=.025
MODELS={"base":"","gut":"g","serum":"s","cgm":"c","blood_cgm":"sc",
        "combined":"scg","prior":"p","prior_others":"psc","prior_all":"pscg"}
TESTS=(("gut","base"),("serum","base"),("cgm","base"),("combined","base"),
       ("combined","blood_cgm"),("serum","cgm"),("gut","cgm"),("prior","base"),
       ("prior_all","prior"),("prior_all","prior_others"))


def design(t,cal,train,ref):
    """Never pass the later examination date to a predictor."""
    v=clipped(t[["base_"+k for k in p.BASE]].to_numpy(float),train)
    w=(v-v[train].mean(0))/v[train].std(0)
    sex=t.sex_code.to_numpy(float)[:,None]
    diary=clipped(t[s.NUTRIENTS].to_numpy(float),train)
    base=np.column_stack([confounders(t,train,True),w,w**2,w*sex,diary,
                          t.frac_lipid,t.frac_cgm,(t.gut_date-t["last"]).dt.days/30,
                          (t.gut_date-t.serum_day).dt.days/30,(t.gut_date-t.endCGM).dt.days/30])
    blocks={k:clipped(t[name].to_numpy(float),train) for k,name in
            zip("gsc",("m_fwd","score_lipid","score_cgm"),strict=True)}
    def measurements(epoch):
        fat,lean=(cal[k].loc[t.index,epoch].to_numpy(float) for k in ("fatmass","lean"))
        check((fat>0).all() and (lean>0).all(),"dated DXA")
        return np.column_stack([np.log(fat/lean),np.log(fat+lean)])
    if ref:
        blocks["p"]=clipped(measurements(ref),train)
    y=measurements("later")
    return base,blocks,y


def models(t,cal,ref):
    train=t.role.eq("discovery").to_numpy()
    check(not set(t.loc[train,FAM])&set(t.loc[~train,FAM]),"training leakage")
    base,z,truth=design(t,cal,train,ref)
    names=[k for k,v in MODELS.items() if set(v)<=set(z)]
    pred=[]
    for name in names:
        cov=np.column_stack([base,*[z[k] for k in MODELS[name]]])
        pred.append(np.column_stack([fc.penalized(cov,y,train,PENALTY) for y in truth.T]))
    return names,truth[~train],np.stack(pred,axis=-1)


def statistics(g,truth,pred):
    e=truth[:,:,None]-pred
    check(np.isfinite(e).all(),"missing predictions")
    return [grouped(np.column_stack([np.ones(len(g)),y,y*y,err**2,np.abs(err)]),
                    g,int(g.max()+1)) for y,err in zip(truth.T,e.transpose(1,0,2),strict=True)]


def metrics(v,m):
    n=v[:,0,None]
    scale=v[:,2,None]-v[:,1,None]**2/n
    check(v.shape[1]==2*m+3 and scale.min()>0,"denominator")
    return 100.*(1.-v[:,3:3+m]/scale),v[:,3+m:]/n


def comparison(names,stats,roles,seed=SEED,draws=B):
    tests=[(names.index(k),names.index(l)) for k,l in TESTS if k in names and l in names]
    def deltas(weight):
        r2=[metrics(weight@z,len(names))[0] for z in stats]
        return np.column_stack([v[:,i]-v[:,j] for v in r2 for i,j in tests])
    point=deltas(np.ones((1,len(roles))))[0]
    rng=np.random.default_rng(seed)
    dist=np.vstack([deltas(fc.weights(roles,rng,min(250,draws-b))) for b in range(0,draws,250)])
    sd=dist.std(axis=0,ddof=1)
    check((sd>1.e-10).all() and np.isfinite(dist).all(),"bootstrap variation")
    crit=float(np.quantile(np.max(abs(dist-point)/sd,axis=1),1-.05/len(PANELS),method="higher"))
    out={}
    for i,(label,z) in enumerate(zip(OUTCOMES,stats,strict=True)):
        r2,mae=metrics(z.sum(0)[None,:],len(names))
        gains={}
        for j,(u,v) in enumerate(tests):
            k=i*len(tests)+j
            gains[names[u]+"_vs_"+names[v]]=dict(value=float(point[k]),
                  ci=np.quantile(dist[:,k],[.025,.975]).tolist(),
                  simultaneous=[float(point[k]+a*crit*sd[k]) for a in (-1.,1.)])
        out[label]=dict(r2=r2[0].tolist(),mae=mae[0].tolist(),gains=gains,
            by_panel={k:metrics(z[roles==k].sum(0)[None,:],len(names))[0][0].tolist() for k in s.EVAL})
    return out,crit


def analyze(t,cal,ref):
    test=t.loc[t.role.isin(s.EVAL)]
    g,units=pd.factorize(test[FAM])
    roles=test.groupby(FAM).role.first().reindex(units).to_numpy()
    size=t.loc[t.role.eq("discovery"),FAM].nunique()
    check(len(t)==len(test)+t.role.eq("discovery").sum() and t.groupby(FAM).role.nunique().max()==1,
          "training split")
    info=dict(training=len(t)-len(test),train_families=int(size),test=len(test),families=len(units))
    if min(len(units),size)<65 or min((roles==k).sum() for k in s.EVAL)<15:
        return info
    names,truth,pred=models(t,cal,ref)
    stats=statistics(g,truth,pred)
    results,crit=comparison(names,stats,roles)
    return dict(**info,names=names,results=results,critical=crit)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=p.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(p.__file__)),"partition version")
    d,cal,tr,ev,ab,_=f.input_data()
    t,spec=a.anchors(d,tr,ev,ab)
    ok=a.eligible(t,cal["fatmass"].loc[t.index],"with_cgm")
    rows={}
    for panel,ref in zip(PANELS,("","stool"),strict=True):
        use=ok&p.support(d,cal,ref).loc[t.index]
        r=rows[panel]=analyze(t.loc[use],cal,ref)
        print("SET",panel,r["training"],r["test"],r["families"],r.get("names"))
        for key,h in r.get("results",{}).items():
            print(key," ".join("%.4f"%x for x in h["r2"]))
            for nm,v in h["gains"].items():
                print(key,nm,"%+.4f [%+.4f,%+.4f] joint [%+.4f,%+.4f]"%
                      (v["value"],*v["ci"],*v["simultaneous"]))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),forecast=sha(Path(fc.__file__)),
                    seed=SEED,draws=B,penalty=PENALTY,profiles=spec,results=rows))
    print("INCREMENT VERIFIED",sha(dest))


if __name__=="__main__":
    main()
