"""Separate diary-eligible relatives from families added by the survey design.

The earlier diary-first analysis required an eligible diary ending before
the stool. Distinguish the earlier eligible individuals, any relatives, and
families with no member in that eligible roster. The new stratum was already
seen in the pooled screen. Comparisons are internal checks of generalization,
not a second untouched test cohort. Never use a follow-up diary as exposure.
    python -B profiles/serum_entry.py
"""
import os
from pathlib import Path
import sweep as s
import serum_clinical as c
import serum_extension as ext
import serum_forward as m
import numpy as np
import pandas as pd
from inventory import WORK, FAM, check, sha, write
from paths import zscore, clipped, adjusted
from scipy.stats import t as student

OUT=WORK/"serum_entry"
TARGETS=("serum","fat_lean","pctfat","sos","tg","nmr_apob","pulse","sleep_hr")
GROUPS=("new","diary")
LEVELS=("basic","adjusted")


def partition(t,d,eligible,family):
    previous=d.loc[eligible]
    has=t.index.isin(previous.index)
    relative=t[FAM].isin(family.loc[previous.index])
    check(relative.loc[has].all() and previous.fiber.notna().all(),"diary roster")
    v=t.loc[~relative].copy()
    u=t.loc[has].copy()
    u["recorded"]=previous.fiber.reindex(u.index)
    check(not set(v[FAM])&set(u[FAM]) and u.recorded.notna().all(),"disjoint families")
    return {"new":v,"diary":u}


def test(t,z,k,label):
    ok=t[c.a.SIZE].notna().all(axis=1)&z.loc[t.index,"later"].notna()
    v=t.loc[ok]
    w=z.loc[v.index]
    g,fam=pd.factorize(v[FAM])
    report=dict(n=len(v),nf=len(fam))
    if len(fam)<ext.MIN:
        return report
    check((w.later_date-v.gut_date).dt.days.between(*ext.fc.LAGS).all(),"future measurement")
    y=m.f.measures(w,k)[:,0]
    h=m.covariates(v.assign(y1=w.later_date))
    adj=c.models(v)[2][1]
    u=zscore(clipped(v.micro.to_numpy(float)))
    names=["plant","full"]+(["recorded"] if label=="diary" else [])
    fields=["x_predicted","full_fiber"]+(["recorded"] if label=="diary" else [])
    x=zscore(clipped(v[fields].to_numpy(float)))
    estimates={}
    for name,a in zip(names,x.T,strict=True):
        for level,design in zip(LEVELS,[h,np.column_stack([h,adj])],strict=True):
            estimates[name+"."+level]=m.f.coefficients(design,a,u,y,g)
    report.update(tests=estimates,correlation=np.corrcoef(np.column_stack([x,u]).T).tolist(),
                  days=float((w.later_date-v.gut_date).dt.days.median()))
    return report


def compare(left,right):
    if not all("tests" in r for r in (left,right)):
        return {}
    out={}
    df=min(left["nf"],right["nf"])-1
    for key,z in left["tests"].items():
        other=right["tests"][key]
        diff=z["ab"]-other["ab"]
        se=float(np.hypot(z["sab"],other["sab"]))
        check(se>0.,"variance")
        out[key]=dict(difference=diff,se=se,p=float(2*student.sf(abs(diff/se),df)))
    return out


def analyze(groups,cal):
    rows={}
    paths=[]
    for k in TARGETS:
        r={key:test(t,cal[k],k,key) for key,t in groups.items()}
        for row in r.values():
            paths.extend((v,v["joint"]) for v in row.get("tests",{}).values())
        r["gap"]=compare(r["new"],r["diary"])
        paths.extend((v,v["p"]) for v in r["gap"].values())
        rows[k]=r
    size=len(TARGETS)*(2+3+2)*len(LEVELS)
    p=[v for _,v in paths]
    for (record,_),u,w in zip(paths,adjusted(p,size=size),adjusted(p,"bh",size),strict=True):
        record.update(holm=float(u),q=float(w))
    return rows,size


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=c.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(c.__file__)),"clinical source")
    t,cal,info=c.prepare()
    (d,_,_)=info[0]
    family=info[-1]
    panels=partition(t,d,ext.fc.eligible(d),family)
    sizes={k:[len(w),int(w[FAM].nunique())] for k,w in panels.items()}
    print("STRATA",sizes)
    rows,size=analyze(panels,cal)
    for k,r in rows.items():
        for group in GROUPS:
            w=r[group]
            terms=w.get("tests",{})
            print(k,group,ext.audit.show(w["n"]),*[
                np.round([v[z] for z in ("ab","joint","holm")],6).tolist() for v in terms.values()])
        if r["gap"]:
            print(k,"gap",*[np.round([v[z] for z in ("difference","p","holm")],6).tolist()
                            for v in r["gap"].values()])
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),sizes=sizes,grid=size,rows=rows))
    print("SERUM ENTRY VERIFIED",sha(dest))


if __name__=="__main__":
    main()
