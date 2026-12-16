"""Same-day seated pulse and ECG, paired comparisons and forward checks.

The two readings are averaged in beats per minute. An instrument difference
and concurrent sleep and glucose phenotypes are controls. No timing of the
exposure relative to a baseline examination is inferred from a stage label.
The only prospective contrasts use a dated repeat visit. Exploration only.
    python -B profiles/heart.py
"""
import os
from pathlib import Path
import pressure_parts as p
import sweep as s
import time_panel as tp
import attenuation as a
import numpy as np
import pandas as pd
from inventory import WORK, RAW, KEY, PID, FAM, check, sha, write, read, date
from paths import adjusted, orthogonal, zscore, clipped, many, grouped
from scores import confounders
from phenotypes import AWAY, distinct
from panel_ranks.ranks import gap_bounds

OUT=WORK/"heart"
DIETS=p.DIETS
VIEWS={"clinic":("seated","ecg","average","ecg_minus_pulse"),
       "night":("average","sleep","awake_minus_sleep"),
       "sensor":("average","meanCGM","trained_CGM")}
K=len(DIETS)*len(s.MODEL)*sum(map(len,VIEWS.values()))
REPEATED=("seated","ecg","average","ecg_minus_pulse")
CLOCKS=("past","future","forward","change")
SUBSETS=("seated_only","same_day","before_diary")
TEMP=len(DIETS)*(1+2*len(REPEATED))*len(CLOCKS)


def align(t,sensor,stage,prefix):
    page=sensor.loc[sensor.research_stage.eq(stage)].copy()
    page["day"]=date(page.collection_date)
    page["hr_bpm"]=page.hr_bpm.where(page.hr_bpm.gt(0)&np.isfinite(page.hr_bpm))
    m=distinct(page,PID,["hr_bpm","day"]).reindex(t.index)
    valid=page.groupby(PID).day.agg(["size","count"])
    ok=valid["size"].eq(valid["count"]).reindex(t.index,fill_value=False)
    same=ok&m.day.eq(t[prefix+"pulse_date"])
    u=t[prefix+"pulse"].where(t[prefix+"pulse"].gt(0))
    v=m.hr_bpm.where(same)
    return pd.DataFrame(dict(seated=u,ecg=v,average=(u+v)/2.,ecg_minus_pulse=v-u),index=t.index)


def measurements(t):
    key=[*KEY,"array_index"]
    flag="MDC_ECG_LEAD_II__ecg_quality"
    def load(name,cols):
        r=read(RAW/("ecg/"+name+".parquet"),[*key,*cols],t)
        return r.loc[r.cohort.eq("10k")&r.research_stage.isin(["00_00_visit",AWAY])]
    raw=load("ecg",["collection_date","hr_bpm"])
    q=load("ecg_qc",[flag])
    good=raw.merge(q.loc[q[flag].eq("Excellent"),key],on=key,validate="one_to_one")
    left=align(t,good,"00_00_visit","base_")
    right=align(t,good,AWAY,"wave2_")
    return left,right


def windows(t,z,score):
    day=t.base_pulse_date
    same=z.average.notna()
    within=same&(t.base_sleepHR_date-day).dt.days.ge(-30)&(t.base_sleepHR_end-day).dt.days.le(30)
    night=within&t.sleepHR.gt(0)
    cg=(same&t.device.notna()&t.meanCGM.notna()&(t.startCGM-day).dt.days.ge(-30)&
        (t.endCGM-day).dt.days.le(30)&np.isfinite(score))
    y=z.assign(sleep=t.sleepHR,awake_minus_sleep=z.average-t.sleepHR,
               meanCGM=t.meanCGM,trained_CGM=score)
    return y,dict(clinic=same,night=night,sensor=cg)


def estimate(t,x,y,model,view):
    g,ids=pd.factorize(t[FAM])
    if len(ids)<100:
        return None
    c=confounders(t,np.ones(len(t),bool),view=="sensor")
    if model=="extended":
        c=np.column_stack([c,s.extra(t,x)])
    q=orthogonal(c)
    u=clipped(np.column_stack([t[x],t[x+"_ordinary"],y]))
    v=zscore(u)
    r=many(q,v[:,0],v[:,1],v[:,2:],g)
    point,h=a.associations(q,v)
    check(np.allclose(point[2],r["ab"]),"fitted products")
    raw=point[2]*u[:,2:].std(0,ddof=1)
    rows={k:dict(n=len(t),families=len(ids),a=float(r["a"]),b=float(b),ab=float(ab),
                 joint=float(p0),per_sd_diet=float(scale)) for k,b,ab,p0,scale in
          zip(VIEWS[view],r["b"],r["ab"],r["joint"],raw,strict=True)}
    contrasts=[]
    mat=[]
    if view!="clinic":
        err=grouped(h[2],g,len(ids))*np.sqrt(len(ids)/(len(ids)-1)*(len(t)-1)/(len(t)-q.shape[1]-2))
        for j in ([1] if view=="night" else [1,2]):
            u,w=point[2,0],point[2,j]
            contrasts.append(dict(target=VIEWS[view][j],gap=float(abs(u)-abs(w)),signed=[float(u-w),float(u+w)]))
            mat.extend([err[:,0]-err[:,j],err[:,0]+err[:,j]])
    return rows,contrasts,mat,ids


def cross_section(d,z,cg,seed,reps=19999):
    check(d.index.equals(z.index) and d.role.nunique()==1 and d.role.iloc[0] in s.EVAL,"single cohort")
    valid=s.common_rows(d)
    ids=pd.Index(d[FAM].unique())
    estimates,contrasts,blocks,counts={},{},[],{}
    for x in DIETS:
        data,windows0=windows(d,z,cg[x])
        for view,mask in windows0.items():
            use=valid&mask.to_numpy()
            t=d.loc[use]
            y=data.loc[use,list(VIEWS[view])].to_numpy(float)
            if view in counts:
                check(len(t)==counts[view]["n"],"matched diets")
            counts[view]=dict(n=len(t),pre_stool=int(t.base_pulse_date.lt(t.gut_date).sum()),
                              pre_diary=int(t.base_pulse_date.lt(t["first"]).sum()),
                              pair_corr=float(np.corrcoef(y[:,:2].T)[0,1]) if len(t)>100 else None)
            for model in s.MODEL:
                ref=estimate(t,x,y,model,view)
                if ref is None:
                    continue
                rows,gaps,mat,fam=ref
                stem="/".join([x,model,view])+"/"
                estimates.update({stem+k:r for k,r in rows.items()})
                if mat:
                    contrasts.update({stem+g["target"]:g for g in gaps})
                    slots=ids.get_indexer(fam)
                    check(slots.min()>=0,"family")
                    block=np.zeros((len(ids),len(mat)))
                    block[slots]=np.column_stack(mat)
                    blocks.append(block)
    sd,crit=a.intervals(np.column_stack(blocks),seed,reps=reps)
    for rec,se in zip(contrasts.values(),sd.reshape(-1,2),strict=True):
        bounds=np.array(rec["signed"])[:,None]+crit*se[:,None]*[-1,1]
        rec["bounds"]=gap_bounds(*bounds)
        check(rec["bounds"][0]<=rec["gap"]<=rec["bounds"][1],"magnitude")
    return dict(counts=counts,rows=estimates,gaps=contrasts,critical=crit,tests=len(sd))


def replicate(results):
    u,v=[results[k]["rows"] for k in s.EVAL]
    pairs={}
    for key in sorted(set(u)&set(v)):
        a,b=u[key],v[key]
        ok=min(a["a"],b["a"])>0 and a["b"]*b["b"]>0
        pairs[key]=dict(ab=[a["ab"],b["ab"]],p=max(a["joint"],b["joint"]) if ok else 1.)
    for r,h in zip(pairs.values(),adjusted([z["p"] for z in pairs.values()],size=K),strict=True):
        r["holm"]=float(h)
    return pairs


def follow(t,left,right,reps=19999):
    check(left.index.equals(t.index) and right.index.equals(t.index),"matching")
    baseline=t.base_pulse_date
    valid=(s.common_rows(t)&t["last"].lt(t.gut_date)&baseline.lt(t.gut_date)&
           (t["first"]-baseline).dt.days.le(730)&(t.wave2_pulse_date-t.gut_date).dt.days.between(90,1095))
    ids=pd.Index(t[FAM].unique())
    estimates,blocks,counts={},[],{}
    for panel in SUBSETS:
        names=["seated"] if panel=="seated_only" else list(REPEATED)
        use=valid&left[names].notna().all(1)&right[names].notna().all(1)
        if panel=="before_diary":
            use &= baseline.lt(t["first"])
        d=t.loc[use]
        g,units=pd.factorize(d[FAM])
        counts[panel]=dict(n=len(d),families=len(units))
        if len(units)<100:
            continue
        c=np.column_stack([confounders(d,np.ones(len(d),bool)),d.holdout])
        deriv=[]
        for target in names:
            data=pd.DataFrame(dict(past_hr=left.loc[use,target],future_hr=right.loc[use,target]))
            y,sd=tp.clocks(data,"hr")
            for x in DIETS:
                f,m=zscore(clipped(d[[x,x+"_ordinary"]].to_numpy(float))).T
                vals=tp.fit(c,f,m,y,g,sd)
                for clock,(u,v,p0) in zip(tp.STAGES,vals,strict=True):
                    if clock in CLOCKS:
                        key="/".join([panel,target,x,clock])
                        estimates[key]=dict(a=float(u[0]),b=float(u[1]),ab=float(u[2]),p=p0)
                        deriv.append(v)
        pos=ids.get_indexer(units)
        check(pos.min()>=0,"unaligned families")
        z=np.zeros((len(ids),len(deriv)))
        z[pos]=grouped(np.column_stack(deriv),g,len(units))*np.sqrt(len(units)/(len(units)-1))
        blocks.append(z)
    sd,crit=a.intervals(np.column_stack(blocks),109669,reps=reps,quantile=.95)
    q=adjusted([z["p"] for z in estimates.values()],size=TEMP)
    for e,sig,h in zip(estimates.values(),sd,q,strict=True):
        e.update(holm=float(h),ci=[float(e["ab"]+j*sig) for j in [-1.96,1.96]],
                 simultaneous=[float(e["ab"]+j*sig) for j in [-crit,crit]])
    return dict(counts=counts,rows=estimates,critical=crit,tests=TEMP)


def inputs():
    data=s.joined()
    tr=data.loc[data.role.eq("discovery")]
    d,_,_=s.evaluation_scores(data)
    f=s.training_panel(tr)
    cols=[k for k in f if s.group(k)=="cgm"]
    weights=s.learn(tr,f[cols],["cgm"])
    check(s.fingerprint(weights)==s.get(WORK/"cgm_field/estimates.json")["weights"],"CGM weights")
    raw=s.assemble(d,[*cols,*p.OTHER])
    cg={x:s.score_profile(raw,weights["cgm",x])[0] for x in DIETS}
    left,right=measurements(d)
    ok=left.average.notna()
    check(np.allclose(left.loc[ok,"ecg"],raw.loc[ok,p.OTHER[0]]) and
          np.allclose(d.sleepHR,raw[p.OTHER[1]],equal_nan=True),"visit alignment")
    check(np.array_equal(np.isfinite(cg["fiber"]),np.isfinite(cg["upf"])),"comparative support")
    return d,left,right,cg


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=p.OUT/"estimates.json"
    prior=s.get(parent)
    check(prior["code"]==sha(Path(p.__file__)) and s.check_dirs()==s.get(s.SAVETO/"checks.json")["code"],
          "pressure code")
    t,left,right,cg=inputs()
    results={}
    for i,role in enumerate(s.EVAL):
        take=t.role.eq(role).to_numpy()
        r=results[role]=cross_section(t.loc[take],left.loc[take],{x:cg[x][take] for x in DIETS},71016+i)
        print("SAMPLE",role,r["counts"])
        for k,u in r["gaps"].items():
            if "basic" in k:
                print(role,k,"gap%+.4f [%+.4f,%+.4f]"%(u["gap"],*u["bounds"]))
    z=replicate(results)
    print("CONCURRENT",K,len(z),"pass",sum(v["holm"]<.05 for v in z.values()))
    for k,u in z.items():
        if "basic" in k or u["holm"]<.05 or k.endswith("clinic/average"):
            print("%-43s %+.5f %+.5f H%.5g"%(k,*u["ab"],u["holm"]))
    q=follow(t,left,right)
    print("REPEAT",q["counts"],TEMP,len(q["rows"]))
    for panel,target in [("seated_only","seated"),("same_day","average"),("before_diary","average")]:
        for x in DIETS:
            prefix="/".join([panel,target,x])
            if prefix+"/past" in q["rows"]:
                values=[q["rows"][prefix+"/"+k] for k in CLOCKS]
                print(prefix," ".join("%+.5f H%.4g"%(v["ab"],v["holm"]) for v in values))
    print("REPEAT PASS",[k for k,v in q["rows"].items() if v["holm"]<.05])
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),results=results,
                    comparisons=z,tests=K,repeat=q))
    print("HEART VERIFIED",sha(dest))


if __name__=="__main__":
    main()
