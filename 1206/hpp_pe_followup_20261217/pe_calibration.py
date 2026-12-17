"""Do cooked portions track diary vegetables and the three bacteria?

Compare separate proxies and the two portions in one model. Repeat in
households outside survey/serum calibration AND outside the 690 paired
stools. No later serum outcome is available for validation in this panel.
"""
import pe_core as p
import pe_stats as st
import pe_reference as ref
import pe_longitudinal as ln
import numpy as np
import pandas as pd
from inventory import check,FAM

NAMES=(*p.LABELS,"triad")


def independent(r,v):
    d,_,tr,_,_,family,_,_,_,fit=r.parts
    panel=p.co.serum_dates()
    allow=d.r_ordered.eq(True)&~p.co.excluded(d,panel,family)
    t=ln.sh.track.rpt.visits(d.loc[allow].copy()).dropna(subset=ln.sh.ch.EXTRA)
    check(len(t)==690,"paired stool set")
    held=pd.concat([family.loc[panel.index],family.loc[t.index],family.loc[d.index[fit|tr]]])
    return ~v[FAM].isin(held)


def controls(u):
    a=(u.age_calendar_years-50.)/10
    b=u.sex_code
    r=(u.y0-pd.Timestamp("2019-01-01")).dt.days/365.25
    return np.c_[np.ones(len(u)),a,b,a*a,a*b,r,np.sin(2*np.pi*r),np.cos(2*np.pi*r),
                 (u.gut_date-u.y0).dt.days/30,u.log_days,np.log(u.log_kcal)].astype(float)


def fit(c,x,y,d,g):
    a=st.test(np.c_[c,d],x,y,g)[0]
    bet,inf,*_=p.st.fit(np.c_[c,d],np.c_[x,d*x],y,g)
    h=p.st.interval(bet[1],inf[:,1])
    def corr(i):
        return float(np.corrcoef(x[i],y[i])[0,1])
    return dict(n=len(g),nchanged=int(d.sum()),r=corr(slice(None)),r_no=corr(d==0),
        r_yes=corr(d==1),shared=a,interaction=h,slopes=[float(bet[0]),float(bet.sum())])


def analyze(v,keep):
    tests=[]
    paths=[]
    rows={}
    for group,ok in (("all",v.changed.notna()),("separate",keep),
                     ("before",keep&v.question.lt(v.y0))):
        print("BASE",group,int(ok.sum()),v.loc[ok,FAM].nunique(),int(v.loc[ok,"changed"].sum()),flush=True)
        for a,b in (("cooked","log_fiber"),("uncooked","log_fiber"),("model","log_density"),
                    ("cooked","log_other"),("cooked","uncooked")):
            u=v.loc[ok&v[a].notna()&v[b].notna()]
            d=u.changed.to_numpy(float)
            if min(d.sum(),len(u)-d.sum())<30:
                continue
            x,y=p.io.dosage(u[[a,b]].to_numpy(float)).T
            g=p.groups(u[FAM])
            z=fit(controls(u),x,y,d,g)
            if a=="cooked" and b=="log_fiber":
                w=p.io.dosage(u.triad.to_numpy(float))
                z["product"]=float(np.corrcoef(x*w,y*w)[0,1])
            tests.extend([z["shared"],z["interaction"]])
            rows[group+"."+a+"."+b]=z
        u=v.loc[ok&v.cooked.notna()&v.uncooked.notna()]
        c=controls(u)
        d=u.changed.to_numpy(float)
        if min(d.sum(),len(u)-d.sum())>=30:
            for a,b in (("cooked","uncooked"),("uncooked","cooked")):
                x,w,y=p.io.dosage(u[[a,b,"log_fiber"]].to_numpy(float)).T
                z=fit(np.c_[c,w,d*w],x,y,d,p.groups(u[FAM]))
                tests.extend([z["shared"],z["interaction"]])
                rows[group+".partial."+a]=z
        for exp in ("log_fiber","log_density","cooked"):
            u=v.loc[ok&v[exp].notna()]
            c=np.c_[controls(u),p.io.dosage(u.PE.to_numpy(float))]
            d=u.changed.to_numpy(float)
            if min(d.sum(),len(u)-d.sum())<30:
                continue
            x=p.io.dosage(u[exp].to_numpy(float))
            for marker in NAMES:
                y=p.io.dosage(u[marker].to_numpy(float))
                z=fit(c,x,y,d,p.groups(u[FAM]))
                paths.extend([z["shared"],z["interaction"]])
                rows[group+"."+exp+"."+marker]=z
    for t in (tests,paths):
        p.st.correct(t,"holm")
    return rows


def main():
    p.prepare()
    p.result("pe_reference")
    p.result("pe_tracking")
    r=p.cohort()
    v=ref.panel(r)
    keep=independent(r,v)
    rows=analyze(v,keep)
    for k,z in rows.items():
        h,i=z["shared"],z["interaction"]
        print(k,z["n"],p.nums(z["r"],z["r_no"],z["r_yes"],z.get("product",0),
            h["beta"],*h["ci"],h["p"],h["holm"],*z["slopes"],i["p"],i["holm"]))
    p.write(__file__,rows,["pe_reference","pe_tracking"])


if __name__=="__main__":
    main()
