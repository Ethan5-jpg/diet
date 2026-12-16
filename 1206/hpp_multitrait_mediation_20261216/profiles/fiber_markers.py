"""Test named measurements rather than a fitted anthropometry score.

Enrollment: restrict both panels to pre-stool measurements with aligned
CGM, body composition and comparators. Use the family-excluded earlier
score from the original study. Separately compare later DXA and synchronized
later measurements to enrollment CGM using the follow-up-excluded fit.
There is no implication that enrollment CGM occurred at follow-up.
    python -B profiles/fiber_markers.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_brackets as b
import fiber_forward as f
import fiber_anchor as anchor
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from paths import clipped, adjusted, zscore
from scores import confounders

OUT=WORK/"fiber_markers"
CAND=("bmi","waist","weight","hip","whr","waist_height","height",
      "pulse","ecg_hr","two_hr","sos","sbp","dbp","grip","imt")
READINGS=("meanCGM","daySD","dayCV","profile")
ANCHORS=("fatmass","vat")
PERIODS=("entry","later")


def glucose(d,tr,ev,ab,entry):
    source=d.loc[d.role.eq("discovery")]
    train=source if entry else d.loc[tr].copy()
    target=d.loc[ev]
    check(not set(train[FAM])&set(target[FAM]),"family separation")
    y=s.training_panel(source).loc[train.index]
    if not entry:
        train["gut_fiber"]=anchor.training_score(train,ab[tr])
    recipe=s.learn(train,y,["cgm"])[("cgm","fiber")]
    raw=s.assemble(target,list(recipe[0]))
    score,coverage=s.score_profile(raw,recipe)
    return target.assign(profile=score,coverage=coverage)


def dated(cal,key,period):
    if key in ("two_hr","waist_height"):
        l,r=("pulse","ecg_hr") if key=="two_hr" else ("waist","height")
        x,t=dated(cal,l,period)
        y,u=dated(cal,r,period)
        value=(x+y)/2 if key=="two_hr" else x/y
        return value.where(t.eq(u)),t
    p="stool" if period=="entry" else "later"
    return cal[key][p],cal[key][p+"_date"]


def common(t,cal,k,upper,period):
    h,when=dated(cal,upper,period)
    mid,day=dated(cal,k,period)
    x=t.assign(high=h,mid=mid,day=when)
    ok=(when.eq(day).reindex(t.index)&t.endCGM.lt(t.gut_date)&t.startCGM.le(t.endCGM)
        &t.device.notna()&t["last"].lt(t.gut_date))
    for a in READINGS[:-1]:
        ok &= t[a].notna()&cal[a].stool_date.loc[t.index].eq(t.endCGM)
    if period=="entry":
        ok &= (x.day-t.startCGM).dt.days.abs().le(31)
    else:
        ok &= (x.day-t.gut_date).dt.days.between(90,1095)
    return x.loc[ok].dropna(subset=["high","mid","fiber","score","profile","coverage"])


def evaluate(t,period):
    roles=("reserved","outside") if period=="entry" else ("discovery","heldouts")
    result={k:{} for k in READINGS}
    for label,role in zip(b.GROUPS,(*roles,"pooled"),strict=True):
        if role=="pooled":
            u=t
        elif role=="heldouts":
            u=t.loc[t.role.isin(s.EVAL)]
        else:
            u=t.loc[t.role.eq(role)]
        if u[FAM].nunique()<b.NTEST:
            continue
        adjust=confounders(u,np.ones(len(u),bool),True)
        c=np.column_stack([adjust,u.coverage,(u.day-u.gut_date).dt.days/365,
                           (u.gut_date-u["last"]).dt.days/30,
                           pd.get_dummies(u.role,dtype=float)])
        for name,obs in result.items():
            outcomes=u[[name,"mid","high"]].to_numpy(float)
            obs[label]=b.evaluate(u,u.fiber,u.score,outcomes,c)
    ans={}
    for key,z in result.items():
        if "pooled" in z and "ab" in z["pooled"]:
            p=z["pooled"]
            first=b.combined(z)
            ans[key]=dict(n=len(t),pooled=p,replication=first,
                          groups={r:z[k] for r,k in zip(roles,s.EVAL,strict=True) if k in z})
    return ans


def correct(rows):
    # The exposure/mediator pair, design and participants are identical
    # across glucose definitions. Do not count the same middle path four times.
    planned=len(CAND)*len(ANCHORS)*len(PERIODS)*2
    for panel in ("pooled","replication"):
        tests=[]
        for table in rows.values():
            available=[z[panel] for z in table.values() if z[panel]]
            if available:
                p=[z["joint" if panel=="pooled" else "path"] for z in available]
                check(np.ptp(p)<1.e-8,"changed support")
                tests.append((available,p[0]))
        for (items,_),h in zip(tests,adjusted([v for _,v in tests],size=planned),strict=True):
            for z in items:
                z["path_holm"]=float(h)
        slots=[z[panel] for tab in rows.values() for z in tab.values() if z[panel]]
        pv=[w["p" if panel=="pooled" else "rank"] for w in slots]
        for v,h in zip(slots,adjusted(pv,size=planned*len(READINGS)),strict=True):
            v["rank_holm"]=float(h)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=b.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(b.__file__)),"bracket source")
    d,cal,tr,ev,ab,_=f.input_data()
    rows={}
    for period in PERIODS:
        entry=period=="entry"
        sample=d.role.isin(s.EVAL) if entry else ev
        t=glucose(d,tr,sample,ab,entry)
        t["score"]=t["gut_fiber" if entry else "m_fwd"]
        for k in CAND:
            for upper in ANCHORS:
                u=common(t,cal,k,upper,period)
                rows[".".join([period,upper,k])]=evaluate(u,period)
    correct(rows)
    for key,tab in rows.items():
        if not tab:
            print("limited",key)
            continue
        r=tab["meanCGM"]
        p=r["pooled"]
        v=r["replication"]
        n=sum(bool(a["replication"] and a["replication"]["intermediate"]) for a in tab.values())
        print(key,r["n"],*["%+.4f"%a for a in p["ab"]],"P%.4g R%.4g"%(p["path_holm"],p["rank_holm"]),
              "B%.4g"%v["path_holm"] if v else "limited","mid",n)
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),tests=rows,
                    forward=sha(f.OUT/"estimates.json")))
    print("MARKERS VERIFIED",sha(dest))


if __name__=="__main__":
    main()
