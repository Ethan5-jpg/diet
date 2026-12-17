"""Baseline-only, within-person and product-level tests of pita fiber density.

No post-baseline habits or change covariates enter the prospective model.
Contrast energy allocated to higher vs lower fiber entries at fixed total
pita energy, pita days and all other fiber. Include direct lead controls
and changes. Cutpoints are sensitivity choices, not labeling standards.
"""
import gbase as g
import gcohort as h
import gfood as f
import glabels as l
import gfiner as d
import gportions as u
import grain_pita as pt
import gserum as a
import gfocal as foc
from gbase import p,check,PID
import numpy as np

CUTS=(1.,1.5,2.,2.5)


def data(t,days):
    ev=h.load(t,days)
    x,w,omit,_=pt.portions(t,days,ev)
    v=f.grain_rows(ev,days)
    v["portion"]=10*v.kcal/(v.energy_kcal*v.n)
    v["freq"]=1./v.n
    lab,z=d.derive(v)
    idx=lab.eq("flat")&z.pita&v.kcal.gt(0)
    hi={}
    info={}
    for cut in CUTS:
        mask=idx&(100*v.fiber>=cut*v.kcal)
        hi[str(cut)]=pt.collapse(t,v,mask)[:,1]
        if v.loc[mask,PID].nunique()<10:
            continue
        groups={}
        for key,v0 in dict(higher=mask,lower=idx&~mask).items():
            q=v.loc[v0]
            if q[PID].nunique()<10:
                continue
            tags={}
            for k in ("light","whole","white","rye","spelt","multi","mixed"):
                m=q.loc[z.loc[q.index,k]]
                if m[PID].nunique()>=10:
                    tags[k]=float(m.portion.sum()/q.portion.sum())
            groups[key]=dict(n=int(q[PID].nunique()),density=float(q.value.sum()/q.portion.sum()),
                  energy=float(q.portion.mean()),share=float(q.portion.sum()/v.loc[idx,"portion"].sum()),
                  top=float(q.groupby("full").portion.sum().max()/q.portion.sum()),tags=tags)
        info[str(cut)]=groups
    return x,w["pita"],hi,omit,info


def evaluate(c,gid,x,w,high,y,omit):
    v,k,freq=w.T
    other=pt.remaining(x,"pita",v)
    normal=np.ones(len(x),bool)
    users=np.abs(k)>1.e-8
    rows={}
    base=np.c_[c,other,k,freq]
    for method,who,z in (("total",normal,base),("eat",users,base),("basic",normal,np.c_[c,k,freq]),
                         ("trim",np.abs(k)<=np.quantile(np.abs(k[users]),.95),base),
                         ("excluding",omit,base)):
        if (who&users).sum()<40 or who.sum()<=z.shape[1]+10:
            continue
        res=u.slope(z[who],p.groups(gid[who]),v[who],y[who])
        if res:
            rows[method]=res
    for cut,e in high.items():
        ok=np.abs(e)>1.e-8
        if min(ok.sum(),(np.abs(k-e)>1.e-8).sum())<30:
            continue
        # +100 kcal per 1000 kcal from above-cut products instead of below-cut.
        res=u.slope(base,gid,e,y)
        if res:
            rows["high"+cut]=dict(higher=int(ok.sum()),**res)
    return rows


def main():
    g.prepare()
    old=g.result("grain_pita")
    out={}
    profile={}
    for tag,t,gid,c,days,logs,raw,taxa in h.family_panels():
        x,w,hi,omit,info=data(t,days[0])
        profile[tag]=info
        print("ITEMS",tag,info.get("1.5"),flush=True)
        base=l.design(t,days[0],t.gut_date)
        m=p.io.dosage(logs[0])
        def fit(z,y):
            return evaluate(z,gid,x,w,hi,y,omit[1])
        if tag=="independent":
            out[tag]=fit(base,m)
            check(np.isclose(out[tag]["total"]["B"]["beta"],old["rows"][tag]["pita.days"]["B"]["beta"]),
                  "matched large panel")
            out[tag+"_rank"]=fit(base,foc.rank(logs[0]))
            continue
        x1,w1,hi1,om1,_=data(t,days[1])
        y=p.io.dosage(logs[1])
        gap=(t.r_gut_date-t.gut_date).dt.days.to_numpy(float)/365.25
        z=np.c_[base,m,gap]
        out["initial"]=fit(base,m)
        out["prospective"]=fit(z,y)
        out["no_baseline_gut"]=fit(np.c_[base,gap],y)
        out["rank"]=fit(np.c_[base,foc.rank(logs[0]),gap],foc.rank(logs[1]))
        centered=[p.io.dosage(v-np.log1p(ab/.0001).mean(1,keepdims=True)) for v,ab in zip(logs,raw)]
        out["clr"]=fit(np.c_[base,centered[0],gap],centered[1])
        out["lead"]=evaluate(np.c_[base,w,x,gap],gid,x1,w1,hi1,m,om1[1])
        out["change"]=evaluate(np.c_[base,gap],gid,x1-x,w1-w,{k:q-hi[k] for k,q in hi1.items()},
                               p.io.dosage(logs[1]-logs[0]),om1[1]&omit[1])
        out["plus_future"]=fit(np.c_[z,x1,w1],y)
    slots=len(out)*(5+len(CUTS))*2
    tests=[v[k] for row in out.values() for v in row.values() for k in g.SPECIES]
    print("FAMILY",a.correct(tests,slots),slots)
    for name,row in out.items():
        for key,w in row.items():
            if key in ("total","high1.5") or name in ("prospective","independent"):
                b=w["B"]
                print("DENSITY",name,key,w.get("higher","-"),g.show(b["beta"],*b["ci"],b["p"],b["holm"],
                      w["residual"],w["E"]["beta"],w["E"]["p"]))
    g.write(__file__,dict(rows=out,profile=profile,slots=slots),["grain_pita"])


if __name__=="__main__":
    main()
