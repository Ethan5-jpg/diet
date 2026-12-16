"""Can conventional blood lipids track the measured baseline lipidomic profile?

Use a routine panel (four tests on one day 0-365 days before serum) to
predict a molecular score in training families without follow-up outcomes. Check association and calibration in
other families with both assays. Apply identical weights to historical and
future routine panels. These derived values are NEVER measured molecular
follow-up. They cannot validate stability of the bridge at visit 2.
    python -B profiles/fiber_bridge.py
"""
import os
from pathlib import Path
import sweep as s
import fiber_forward as f
import fiber_anchor as anchor
import fiber_calendar as fc
import numpy as np
import pandas as pd
from inventory import WORK, FAM, PID, check, sha, write
from paths import adjusted, clipped, zscore, orthogonal
from phenotypes import read_clinical
from scores import confounders

OUT=WORK/"fiber_bridge"
ASSAYS=["tg","hdl","ldl","tc"]


def clinical(d):
    t,names=read_clinical(d,"blood")
    check(set(ASSAYS)<=set(names),"lipids")
    return fc.daily(t,ASSAYS)


def closest(d,daily):
    check(not daily.duplicated([PID,"date"]).any() and d.index.is_unique,"daily assays")
    t=daily.loc[daily[ASSAYS].gt(0).all(1)&np.isfinite(daily[ASSAYS]).all(1)].copy()
    t[ASSAYS]=np.log(t[ASSAYS].astype(float))
    t=t.loc[t[PID].isin(d.index)]
    early=(t[PID].map(d["first"])-t.date).dt.days
    after=(t.date-t[PID].map(d.gut_date)).dt.days
    aligned=(t[PID].map(d.serum_day)-t.date).dt.days
    out={}
    for key,ok,asc in (("aligned",aligned.between(0,365)&after.lt(0),False),
                       ("near",aligned.between(0,90)&after.lt(0),False),
                       ("prior",early.between(1,730),False),
                       ("later",after.between(90,1095),True)):
        z=t.loc[ok].sort_values("date",ascending=asc).drop_duplicates(PID)
        out[key]=z.set_index(PID).reindex(d.index)
    return out


def train(frame,u,assays):
    valid=frame[assays].notna().all(1)&u.notna()
    raw=frame.loc[valid,assays].to_numpy(float)
    target=u.loc[valid].to_numpy(float)
    check(len(target)>=100,"training sample")
    lo,hi=np.quantile(raw,[.01,.99],axis=0)
    z=np.clip(raw,lo,hi)
    center,scale=z.mean(0),z.std(0)
    x=(z-center)/scale
    gram=x.T@x+.05*len(x)*np.eye(len(assays))
    b=np.linalg.solve(gram,x.T@(target-target.mean()))
    check(np.linalg.norm(b)>1.e-9,"constant bridge")
    return assays,lo,hi,center,scale,b,target.mean(),len(target)


def project(model,frame):
    cols,lo,hi,center,sd,b,mu,n=model
    raw=frame[cols].to_numpy(float)
    return pd.Series((np.clip(raw,lo,hi)-center)/sd@b+mu,index=frame.index)


def validation(d,fitted,y,frame,select):
    good=select&fitted.notna()&y.notna()
    t=d.loc[good]
    out=dict(n=len(t),nf=int(t[FAM].nunique()))
    if out["nf"]<100:
        return out
    h=fitted.loc[good].to_numpy(float)
    z=y.loc[good].to_numpy(float)
    cor=float(np.corrcoef(h,z)[0,1])
    q=orthogonal(confounders(t,np.ones(len(t),bool)))
    v=np.column_stack([h,z])
    u=v-q@(q.T@v)
    adj=float(np.corrcoef(u.T)[0,1])
    beta=float(np.cov(h,z)[0,1]/np.var(h,ddof=1))
    r2=float(1-((z-h)**2).sum()/((z-z.mean())**2).sum())
    return dict(**out,r=cor,residual_r=adj,r2=r2,slope=beta,
                days=float((t.serum_day-frame.loc[good,"date"]).dt.days.median()))


def matched_scores(d,tr,ev,ab):
    training=d.loc[tr]
    y=s.training_panel(d.loc[d.role.eq("discovery")]).loc[training.index]
    config=anchor.profiles(training,y,anchor.training_score(training,ab[tr]))
    check(s.fingerprint(config)==s.get(anchor.OUT/"estimates.json")["training"]["hash"],
          "locked serum profile")
    spec=config[("lipid","fiber")]
    values=pd.Series(np.nan,index=d.index)
    values.loc[tr]=s.score_profile(y,spec)[0]
    obs=s.assemble(d.loc[ev],list(spec[0]))
    check(obs.index.equals(d.loc[ev].index),"serum alignment")
    values.loc[ev]=s.score_profile(obs,spec)[0]
    return values.where(anchor.before(d,d.serum_day,"stool"))


def timeline(d,labs,model):
    z=pd.DataFrame(index=d.index)
    for source,dest in [("prior","diary"),("later","later")]:
        z[dest]=project(model,labs[source])
        z[dest+"_date"]=labs[source].date
    out={}
    extras=d[["base_bmi","base_waist","base_hip","base_height",*s.BEHAV,*s.MED]].to_numpy(float).copy()
    for k in anchor.BASE:
        valid=anchor.before(d,d["base_"+k+"_date"],"stool")
        extras[~valid.to_numpy()]=np.nan
    for name,extra in [("common",None),("clinical",extras)]:
        for ref in ("","diary"):
            out[name+"_"+(ref or "level")]=f.fitted(d,z,"predicted",ref,extra)
    return out


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=anchor.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(anchor.__file__)),"anchor source")
    d,_,tr,ev,ab,_=f.input_data()
    d["serum_day"]=anchor.single_draw(d)
    target=matched_scores(d,tr,ev,ab)
    labs=closest(d,clinical(d))
    stats={}
    tests=[]
    for label,assays in [("four",ASSAYS),("tg_only",["tg"])]:
        model=train(labs["aligned"].loc[tr],target.loc[tr],assays)
        fits={}
        for period in ("aligned","near"):
            z=labs[period]
            pred=project(model,z)
            for sample in ("all","discovery","held"):
                use=ev
                if sample!="all":
                    use=ev&(d.role.eq("discovery") if sample=="discovery" else d.role.isin(s.EVAL))
                key=period+"_"+sample
                fits[key]=validation(d,pred,target,z,use)
                print(label,key,model[-1],fits[key])
        results=timeline(d,labs,model)
        stats[label]=dict(training=model[-1],validation=fits,results=results)
        for obj in results.values():
            tests.extend(obj["tests"].values())
    for v,h in zip(tests,adjusted([t["joint"] for t in tests],size=20),strict=True):
        v["holm"]=float(h)
    for k,record in stats.items():
        for mode,obj in record["results"].items():
            print(k,mode,obj["n"]," ".join("%+.4f/%.4g"%(v["ab"],v["holm"]) for v in obj["tests"].values()))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),models=stats))
    print("BRIDGE VERIFIED",sha(dest))


if __name__=="__main__":
    main()
