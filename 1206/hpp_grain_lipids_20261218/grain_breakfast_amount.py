"""Diet near the second blood draw: any use, frequency and dose.

This is a reverse-timing sensitivity analysis. It must not be used as a
prospective diet or as a validation cohort. Keep zero-consumption days.
Condition on consumption, energy, or predicted intake together with their
interactions with both organisms. Estimate portion slopes among users too.
"""
import gbase as g
import gfood as food
import glabels as l
import gcohort as h
import gfocal as f
import gserum as a
import gproxy as z
import gassay as u
import grain_breakfast as b
import grain_breakfast_diary as diary
from gbase import p,PID,check
import numpy as np

SOURCES={"breakfast":("oats","granola","cereal_other"),"oats_granola":("oats","granola")}


def amounts(t,days,ev):
    v=food.grain_rows(ev,days)
    groups=l.assign(v)[0]
    out={}
    for key,parts in SOURCES.items():
        w=v.loc[groups.isin(parts)].copy()
        w["energy"]=w.kcal/w.energy_kcal*1000/w.n
        qty=w.groupby(PID)[["value","energy"]].sum().reindex(t.index,fill_value=0.)
        days_used=w.loc[w.fiber.gt(0)].drop_duplicates(g.DAY)
        freq=(1/days_used.n).groupby(days_used[PID]).sum().reindex(t.index,fill_value=0.)
        out[key]=np.c_[qty.value,qty.energy,freq]
    return out


def component(v):
    use=v>0
    check(use.sum()>=24 and (~use).sum()>=10,"two parts")
    center=np.where(use,(v-v[use].mean())/v[use].std(ddof=1),0.)
    indicator=use.astype(float)-use.mean()
    check(abs(indicator@center)<1.e-7,"within-user dose")
    return indicator,center


def estimate(ctl,h,logs,y,mat,early):
    x,energy,days=mat.T
    q,dose=component(x)
    m=p.io.dosage(logs)
    x0=p.io.dosage(early)
    d=p.io.dosage(x)
    idx=np.ones(len(d),bool)
    top=np.quantile(x[x>0],.9)
    z=np.c_[ctl,y[:,0]]
    tests={}
    for key,t,bg,take in [
            ("diary",d,None,idx),("log",p.io.dosage(np.log1p(x)),None,idx),
            ("any",q,None,idx),("days",p.io.dosage(days),None,idx),
            ("energy",p.io.dosage(energy),None,idx),("any_at_mean",q,dose,idx),
            ("dose",dose,q,idx),("meal_energy_fixed",d,p.io.dosage(energy),idx),
            ("frequency_fixed",d,p.io.dosage(days),idx),
            ("diary_given_prediction",d,x0,idx),("prediction_given_diary",x0,d,idx),
            ("exclude_upper_decile",d,None,x<=top),("users",dose,None,x>0)]:
        c=z if bg is None else np.c_[z,bg,bg[:,None]*m]
        matrix=np.c_[c,t,m,t[:,None]*m][take]
        rank=np.linalg.matrix_rank(matrix)
        if (take.sum()-rank<12 or rank!=np.linalg.matrix_rank(c[take])+5 or
           ((x>0)&take).sum()<20):
            continue
        u=f.fit(c[take],t[take],m[take],p.groups(h[take]),y[take,1])
        tests[key]=u
    return tests


def main():
    g.prepare()
    ref=g.result("grain_breakfast_diary")["late"]
    g.result("grain_breakfast")
    v=a.inputs()
    t,q,gid,c,obs=z.donor()
    check(not set(t[g.FAM])&set(v["family"]),"unrelated calibration")
    sample,observed,info=z.cohort_late(v)
    days=g.rec.da.daily(sample)
    summary=g.rec.summaries(sample,days)
    days=days.loc[days.research_stage.eq(p.co.AWAY)]
    vals,_=u.stored(v,u.fields())
    pos,ctl=diary.plans(v,sample,summary,vals)
    h0=v["family"][pos]
    logs=v["logs"][pos]
    y=p.scaled(vals[b.LIPID][pos])
    data=amounts(sample,days,h.load(sample,days))
    pred=z.predict(z.features(q),obs[list(SOURCES)].to_numpy(float),z.features(sample))
    out={}
    for j,(name,mat) in enumerate(data.items()):
        x=mat[:,0]
        check(np.allclose(observed[name],x),"grams reconciled")
        print("INTAKE",name,int((x>0).sum()),g.show(*np.quantile(x[x>0],[.25,.5,.75])))
        for key,design in ctl.items():
            label=name+"|"+key
            r=estimate(design,h0,logs,y,mat,pred[:,j])
            old=ref[label+"|initial"]["observed"]["E"]
            check(np.isclose(old["beta"],r["diary"]["E"]["beta"]),"late diary comparison")
            out[label]=dict(tests=r,users=int((x>0).sum()),quantiles=np.quantile(x[x>0],[.25,.5,.75]).tolist())
    print("SLOTS",a.correct([v0[k] for row in out.values() for v0 in row["tests"].values()
                             for k in g.SPECIES],len(out)*13*2))
    for label,row in out.items():
        for flag,t0 in row["tests"].items():
            w=t0["E"]
            if label.startswith("breakfast") or flag in ("dose","meal_energy_fixed","any_at_mean","users"):
                print("DOSE",label,flag,t0["n"],g.show(w["beta"],*w["ci"],w["p"],w["holm"],w["low"],w["high"]))
    g.write(__file__,dict(rows=out,timing=info),["grain_breakfast_diary","grain_breakfast"])


if __name__=="__main__":
    main()
