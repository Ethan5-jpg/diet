"""Within-person checks for dietary specificity. No second-visit training.

Reconstruct daily nutrition at both visits using matching intake days and source
rules. Reproduce the first visit before testing dietary changes in held-out
families. Test score changes, not clinical mediation or effects of interventions.
Run from the parent directory with python -B profiles/repeated.py.
"""
from pathlib import Path
import os
import sharing as m
import sweep as s
import attenuation as a

import numpy as np
import pandas as pd
from inventory import WORK, FAM, DAY, PID, KEY, check, write, sha, date, read, shared
from longitudinal import SHIFT, differences
from features import FOOD
from phenotypes import AWAY
from scores import clr, confounders
from paths import clipped, zscore, orthogonal, grouped
from transfer import second

OUT=WORK/"diet_changes"
FACTORS={"carbohydrate_g_clean":("carb",400.), "protein_g_clean":("protein",400.),
         "sodium_mg_clean":("sodium",1000.)}
INIT="00_00_visit"


def daily(days,events):
    """Use unique participant-stage-days and the registered event energy check."""
    d=days.loc[days.energy_eligible & days.fiber_eligible].copy()
    check(d.energy_kcal.between(500,4000).all() and not d.duplicated(DAY).any(),"diet days")
    v=events.loc[events.qc_primary_eligible].copy()
    g=v.groupby(DAY,sort=False)
    sums=g[["calories_kcal_clean",*FACTORS]].sum()
    counts=g[list(FACTORS)].count()
    sums["n"]=g.size()
    h=d.set_index(DAY).join(sums,validate="one_to_one")
    ok=np.isclose(h.energy_kcal,h.calories_kcal_clean,rtol=.005,atol=.1)
    check(ok.mean()>.85,"event energy")
    for k,(label,factor) in FACTORS.items():
        obs=counts[k].reindex(h.index)
        good=ok & obs.eq(h.n) & h[k].ge(0)
        h[label]=factor*h[k].where(good)/h.energy_kcal
    h["fiber"]=1000*h.fiber_g/h.energy_kcal
    h["upf"]=h.UPF_lower_pp
    h["upf_high"]=h.UPF_upper_pp
    h["date_check"]=h.index.get_level_values("date")
    by=h.groupby(level=KEY)
    z=by[[*m.NUTRIENTS,"upf_high","energy_kcal"]]
    out=z.mean().where(z.count()>=3).rename(columns={"energy_kcal":"kcal"})
    out["days"],out["first"],out["last"]=by.size(),by.date_check.min(),by.date_check.max()
    return out


def visits(t):
    keys=t[KEY].reset_index(drop=True).copy()
    both=pd.concat([keys,keys.assign(research_stage=AWAY)],ignore_index=True)
    def part(path,cols):
        d=read(path,DAY+cols,t).merge(both,on=KEY,validate="many_to_one")
        d["date"]=date(d.date)
        return d
    days=part(FOOD,["fiber_eligible","energy_eligible","energy_kcal","fiber_g","UPF_lower_pp","UPF_upper_pp"])
    events=part(shared("food_events_clean"),["qc_primary_eligible","calories_kcal_clean",*FACTORS])
    table=daily(days,events)
    u=t.copy()
    for stage,pre in [(INIT,""),(AWAY,"r_")]:
        z=table.xs(("10k",stage),level=("cohort","research_stage")).reindex(u.index)
        for k in z:
            if pre+k in u:
                if k in ("first","last"):
                    check(u[pre+k].eq(z[k]).all(), "dated diary "+pre+k)
                else:
                    check(np.allclose(u[pre+k].to_numpy(float),z[k].to_numpy(float),rtol=1.e-7,
                                      atol=1.e-9,equal_nan=True),"diary replay "+pre+k)
            else:
                u[pre+k]=z[k]
    check((u["last"]<u.gut_date).all() and (u.gut_date<u.r_first).all()
          and (u.r_last<u.r_gut_date).all() and u.r_gap.ge(365).all(), "visit order")
    r=differences(u)
    for name in [*m.NUTRIENTS,"upf_high"]:
        r["d_"+name]=r["r_"+name]-r[name]
    return r


def scores(data,d,reg):
    base,names=s.abundance(data)
    test=data.index.get_indexer(d.index)
    fit=m.training_people(data)
    check(test.min()>=0 and not fit[test].any() and not set(data.loc[fit,FAM])&set(d[FAM]), "training overlap")
    later=second(d,names)
    out={}
    for i,x in enumerate(m.DIETS):
        sel,b,record=m.train(data.loc[fit],base[fit],x,20265101+i)
        check(record==reg["training"][x],"training changes")
        out[x]=(clr(later,sel)-clr(base[test],sel))@b[:,:len(m.CORE)]
    return out


def slopes(c,x,matrix):
    """Slopes for changes, on within-sample SD scales with clipped values held fixed."""
    q=orthogonal(c)
    xx=x-q@(q.T@x)
    yy=matrix-q@(q.T@matrix)
    ss=xx@xx
    check(ss>1.e-9, "no independent dietary change")
    beta=(xx@yy)/ss
    err=yy-xx[:,None]*beta
    inf=xx[:,None]*err/ss+beta*(x[:,None]**2-matrix**2)/(2*(len(x)-1))
    check(abs(inf.sum(0)).max()<1.e-8, "centering")
    return beta,inf


def estimate(d,score_changes,seed):
    check(d[FAM].nunique()>=100 and d.role.isin(s.EVAL).all(), "support")
    g,labels=pd.factorize(d[FAM])
    norms=zscore(clipped(d[["d_"+k for k in m.NUTRIENTS]].to_numpy(float)))
    cc=confounders(d,np.ones(len(d),bool))
    adjust=d[["holdout",*SHIFT]].to_numpy(float)
    inc=clipped(adjust)
    c=np.column_stack([cc,(inc-inc.mean(0))/np.maximum(inc.std(0),1.e-8)])
    values={}
    deriv=[]
    for x in m.DIETS:
        delta=zscore(clipped(score_changes[x]))
        j=m.NUTRIENTS.index(x)
        base,db=slopes(c,norms[:,j],delta)
        record={"basic":(base,db)}
        full=np.linalg.lstsq(np.column_stack([c,norms]),delta,rcond=1.e-10)[0][-len(m.NUTRIENTS):]
        for i,name in enumerate(m.NUTRIENTS):
            z=np.column_stack([c,np.delete(norms,i,axis=1)])
            b,u=slopes(z,norms[:,i],delta)
            check(np.allclose(b,full[i],atol=1.e-8),"joint changes")
            record["given_others_"+name]=(b,u)
        adj,da=record["given_others_"+x]
        record["attenuation"]=(base-adj,db-da)
        if x=="upf":
            upper=zscore(clipped(d.d_upf_high.to_numpy(float)))
            record["upper_bound"]=slopes(c,upper,delta)
        for tag,(b,u) in record.items():
            for k,name in enumerate(m.CORE):
                values[x+"_"+name+"_"+tag]=float(b[k])
                deriv.append(u[:,k])
        for tag in ("basic","given_others_"+x):
            b,u=record[tag]
            values[x+"_difference_"+tag]=float(b[0]-b[3])
            deriv.append(u[:,0]-u[:,3])
    uf=grouped(np.column_stack(deriv),g,len(labels))*np.sqrt(len(labels)/(len(labels)-1))
    se,crit=a.intervals(uf,seed,quantile=.95)
    out={}
    for (key,value),sig in zip(values.items(),se,strict=True):
        out[key]=dict(value=value,ci=[float(value-1.96*sig),float(value+1.96*sig)],
                      joint=[float(value-crit*sig),float(value+crit*sig)])
    return dict(results=out,n=len(d),families=len(labels),comparisons=len(values),critical=crit)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=m.OUT/"estimates.json"
    z=s.get(parent)
    check(z["code"]==sha(Path(m.__file__)) and z["sweep"]==s.check_dirs(),"source")
    data=s.joined()
    d=visits(data.loc[data.role.isin(s.EVAL)&data.r_ordered].copy())
    print("BOTH VISITS RECONCILED",len(d),d[FAM].nunique(),flush=True)
    ok=d[["d_"+k for k in [*m.NUTRIENTS,"upf_high"]]].notna().all(1)
    t=d.loc[ok]
    fit=scores(data,t,z)
    results=estimate(t,fit,911013)
    print("COMPLETE",len(t),results["families"],"tests",results["comparisons"],results["critical"])
    for k,r in results["results"].items():
        if k.endswith("basic") or k.endswith("_"+k.split("_")[0]) or np.prod(r["joint"])>0:
            print("%-44s %+.5f [%+.5f,%+.5f] joint[%+.5f,%+.5f]"%(k,r["value"],*r["ci"],*r["joint"]))
    OUT.mkdir(mode=0o700)
    p=OUT/"estimates.json"
    write(p,dict(code=sha(Path(__file__)),parent=sha(parent),complete=results,
                 eligible=len(d),families=int(d[FAM].nunique())))
    print("CHANGE VERIFIED",sha(p))


if __name__=="__main__":
    main()
