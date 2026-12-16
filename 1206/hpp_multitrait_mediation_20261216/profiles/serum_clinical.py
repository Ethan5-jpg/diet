"""Assess candidate follow-up traits after adjustment for clinical history.

Use the broader, history-first screen and exclude all follow-up families
from the food, stool and serum calibration samples. Compare the same people
before and after including available pre-stool body size and history.
The full survey estimates fibre density and the UPF lower bound separately.
The simultaneous adjustment serves as a specificity analysis. All tests
are exploratory and corrected as a single grid including missing entries.
    python -B profiles/serum_clinical.py
"""
from pathlib import Path
import os
import sweep as s
import serum_extension as ext
import serum_order_refit as ref
import serum_sensitivity as a
import serum_forward as m
import numpy as np
import pandas as pd
from inventory import WORK, FAM, check, sha, write
from paths import zscore, clipped, adjusted

OUT=WORK/"serum_clinical"
TARGETS=("serum","tg","tg_hdl","nonhdl","nmr_apob","fatmass","fat_lean","pctfat",
         "vat","trunk","sos","attenuation","alt","pulse","sleep_hr","dbp","height")
SPECS=("plant","risk","size","full","mutual")
LABELS=("follow","conditioned","change")


def prepare():
    u,cal,meta,info=ext.locked()
    (d,_,_),recipe,_,_,_,family=info
    q,tr,ev=ext.e.calibration(d,u,family)
    check(tr.sum()==meta["exposure"] and not set(family.loc[d.index[tr]])&set(u[FAM]),"survey training")
    v=a.enrich(u)
    src=ref.food_matrix(v,d,q,tr)
    v[["full_fiber","full_upf"]]=ref.calibrated(src,np.arange(len(src[0])))
    check(np.allclose(v.x_predicted,ext.e.predict(v,recipe)),"history exposure")
    return v,cal,info


def models(t):
    risk=np.column_stack([a.habits(t),t[["ls0_na","ls1_na","ls3_na","edu_na"]].to_numpy(float)])
    size=zscore(clipped(t[a.SIZE].to_numpy(float)))
    full=np.column_stack([risk,size])
    other=zscore(clipped(t.full_upf.to_numpy(float)))
    treatments={"plant":t,"full":t.assign(x_predicted=t.full_fiber)}
    return [(treatments[name],more) for name,more in
            [("plant",None),("plant",risk),("plant",full),("full",full),
             ("full",np.column_stack([full,other]))]]


def subset(t,z,k,paired):
    pick=z.later.notna()&z.later_date.notna()&t[a.SIZE].notna().all(axis=1)
    if paired:
        pick &= z.stool.notna()&z.stool_date.notna()
    v=t.loc[pick]
    q=z.loc[pick]
    raw=q[["stool","later"] if paired else ["later"]].to_numpy(float)
    out=dict(n=len(v),nf=int(v[FAM].nunique()))
    if out["nf"]<ext.MIN:
        return out
    if k in m.f.LOG:
        raw=np.log(raw)
    scale=np.clip(raw,*np.quantile(raw,[.01,.99]))[:,-1].std(ddof=1)
    out.update(scale=float(scale),days=float((q.later_date-v.gut_date).dt.days.median()))
    if paired:
        out.update(before_question=ext.audit.show(int(q.stool_date.lt(v.question).sum())),
                   repeat=float(np.corrcoef(raw.T)[0,1]))
    results={}
    for label,(u,ctrl) in zip(SPECS,models(v),strict=True):
        if k=="height" and label in ("size","full","mutual"):
            # The stature comparator is meaningful without conditioning on stature.
            continue
        row=ext.fit(u,q,k,paired,ctrl)
        check(row["n"]==len(v),"matched denominator")
        results[label]=row["tests"]
    out["models"]=results
    return out


def estimates(t,cal):
    rows={k:{flag:subset(t,cal[k],k,flag=="pair") for flag in ("all","pair")} for k in TARGETS}
    terms=[]
    for page in rows.values():
        for flag,labels in (("all",LABELS[:1]),("pair",LABELS[1:])):
            for record in page[flag].get("models",{}).values():
                terms.extend(record[label] for label in labels)
    p=[x["joint"] for x in terms]
    grid=(len(TARGETS)*len(SPECS)-3)*len(LABELS)
    for v,h,q in zip(terms,adjusted(p,size=grid),adjusted(p,"bh",grid),strict=True):
        v["holm"]=float(h)
        v["q"]=float(q)
    return rows,grid


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=ext.OUT/"estimates.json"
    t,cal,_=prepare()
    rows,grid=estimates(t,cal)
    print("HISTORY",len(t),t[FAM].nunique(),grid)
    for k,page in rows.items():
        for flag,r in page.items():
            if "models" not in r:
                print(k,flag,"limited")
                continue
            label="follow" if flag=="all" else "conditioned"
            print(k,flag,r["n"],r["days"],round(r["scale"],4),
                  *[np.round([z[label][j] for j in ("ab","joint","holm")],6).tolist()
                    for z in r["models"].values()])
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),order_code=sha(Path(ref.__file__)),
                    sensitivity=sha(Path(a.__file__)),rows=rows,grid=grid))
    print("SERUM CLINICAL VERIFIED",sha(dest))


if __name__=="__main__":
    main()
