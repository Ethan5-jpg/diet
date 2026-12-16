"""Date each outcome against the participant's complete fiber diary and first stool.

The three serum lipidomics species, NMR measurements, routine tests and DXA
are distinct assays. The two-sided windows count only observations with valid
values. This module records aggregate availability and no personal histories.
    python -B profiles/fiber_calendar.py
"""
import os
from pathlib import Path
import sweep as s
import numpy as np
import pandas as pd
from inventory import WORK, RAW, KEY, FAM, PID, check, read, raw, date, sha, write
from phenotypes import distinct, read_clinical

OUT=WORK/"fiber_calendar"
DXA=("fatmass","vat","pctfat","trunk","lean","android","gynoid","arms","legs",
     "ag","trunk_limb","fat_lean")
LAB=("tg","hdl","tc","ldl","nonhdl","tg_hdl","glu","hba1c","alt","ggt","urate")
LIPID=("tag_49:2","tag_50:0","tag_51:1")
NMR=("total_tg","vldl_tg","hdl_c","ldl_c","apob","apoa1")
CHECKS=("waist","bmi","weight","hip","whr","height","sos","attenuation",
        "sbp","dbp","pulse","grip","imt","sleep_hr","ecg_hr")
CGM=("meanCGM","daySD","dayCV","betweenSD")
PANEL=DXA+LIPID+tuple("nmr_"+k for k in NMR)+LAB+CHECKS+CGM
PRE=("diary","stool")
LAGS=(90,1095)


def eligible(d):
    return (d["first"].le(d["last"])&d["last"].lt(d.gut_date)
            &d.fiber.notna()&d.days.ge(3)&d[FAM].notna())


def daily(t,values):
    """Drop a conflicting assay on that date, before choosing the closest valid day."""
    return distinct(t.dropna(subset=["date"]),[PID,"date"],list(values)).reset_index()


def windows(d,t,k):
    check(not t.duplicated([PID,"date"]).any() and d.index.is_unique,"daily keys")
    y=t.loc[np.isfinite(t[k])&t.date.notna(),[PID,"date",k]].copy()
    y=y.loc[y[PID].isin(d.index[eligible(d)])]
    start=y[PID].map(d["first"])
    stool=y[PID].map(d.gut_date)
    early=(start-y.date).dt.days
    lag=(y.date-stool).dt.days
    out={}
    for name,ok,asc in (("diary",early.between(1,730),False),
                        ("stool",lag.lt(0)&early.le(730),False),
                        ("later",lag.between(*LAGS),True)):
        a=y.loc[ok].sort_values("date",ascending=asc).drop_duplicates(PID)
        v=a.set_index(PID).reindex(d.index)
        out[name]=v[k].astype(float)
        out[name+"_date"]=v.date
    return pd.DataFrame(out,index=d.index)


def assay(d,name,fields):
    """Use visit and array QC for both waves. No mixing of flagged and valid rows."""
    path=RAW/(s.SOURCES[name][0]+".parquet")
    match=KEY+["array_index"]
    columns=match if name in ("ecg","nmr") else KEY
    extra=["quality_score_heart_rate"] if name=="sleep" else []
    t=read(path,[*columns,"collection_date",*fields,*extra],d)
    t=t.loc[t.cohort.eq("10k")].copy()
    t["date"]=date(t.collection_date)
    if name in ("ecg","nmr"):
        is_ecg=name=="ecg"
        source="ecg/ecg_qc" if is_ecg else "nightingale_metabolomics/tags_per_biomarker"
        flags=["MDC_ECG_LEAD_II__ecg_quality"] if is_ecg else [k+"_tag" for k in fields]
        q=read(RAW/(source+".parquet"),match+flags,d)
        t=t.merge(q,on=match,how="inner",validate="one_to_one")
        if is_ecg:
            t=t.loc[t[flags[0]].eq("Excellent")].copy()
        else:
            t[list(fields)]=t[list(fields)].mask(t[flags].notna().to_numpy())
    if name=="sleep":
        t=t.loc[t.quality_score_heart_rate.between(80,100)].copy()
    for k in fields:
        z=pd.to_numeric(t[k],errors="coerce").astype(float)
        t[k]=z.where(np.isfinite(z) if name=="lipid" else np.isfinite(z)&z.gt(0))
    return daily(t,fields)


def tables(d):
    for tag,names in [("anthropometrics",CHECKS[:6]),("liver",CHECKS[6:8]),
                      ("pressure",CHECKS[8:11]),("body",DXA[:5]),("blood",LAB[:4]+LAB[6:])]:
        base,avail=read_clinical(d,tag)
        check(set(names)<=set(avail),tag+" fields")
        t=daily(base,names)
        if tag=="blood":
            t[list(names)]=t[list(names)].where(t[list(names)]>0)
            t["nonhdl"]=(t.tc-t.hdl).where(t.tc>t.hdl)
            t["tg_hdl"]=t.tg/t.hdl
            names=LAB
        if tag=="body":
            codes={"body_comp_"+k+"_fat_mass":k for k in DXA[5:9]}
            r=assay(d,"body",list(codes)).rename(columns=codes)
            t=t.merge(r,on=[PID,"date"],how="outer",validate="one_to_one")
            t["ag"]=t.android/t.gynoid
            t["trunk_limb"]=t.trunk/(t.arms+t.legs)
            t["fat_lean"]=t.fatmass/t.lean
            names=DXA
        yield t,names
    for tag,names in [("lipid",LIPID),("nmr",NMR)]:
        t=assay(d,tag,names)
        if tag=="nmr":
            t=t.rename(columns={k:"nmr_"+k for k in names})
            names=tuple("nmr_"+k for k in names)
        yield t,names
    for tag,k,fields in [("grip","grip",["hand_grip_strength_left","hand_grip_strength_right"]),
                         ("carotid","imt",["imt_left","imt_right"]),
                         ("ecg","ecg_hr",["hr_bpm"]),
                         ("sleep","sleep_hr",["heart_rate_mean_during_sleep"])]:
        t=assay(d,tag,fields)
        t[k]=t[fields].mean(axis=1,skipna=False)
        yield t,[k]


def cgm_windows(d,k):
    """Require every qualified day of a visit to fall on the appropriate side."""
    visits=[]
    for prefix in ("","wave2_"):
        visits.append(pd.DataFrame({PID:d.index,"begin":d[prefix+"startCGM"],
            "end":d[prefix+"endCGM"],"value":d[prefix+k],"device":d[prefix+"device"]}))
    t=pd.concat(visits,ignore_index=True).dropna()
    t=t.loc[t[PID].isin(d.index[eligible(d)])&t.begin.le(t.end)].copy()
    first=t[PID].map(d["first"])
    stool=t[PID].map(d.gut_date)
    prior=(first-t.begin).dt.days.le(730)
    later=(t.begin-stool).dt.days.ge(90)&(t.end-stool).dt.days.le(1095)
    out={}
    for name,ok,when in (("diary",prior&t.end.lt(first),"end"),("stool",prior&t.end.lt(stool),"end"),
                         ("later",later,"begin")):
        tab=t.loc[ok].sort_values(when,ascending=name=="later").drop_duplicates(PID)
        z=tab.set_index(PID).reindex(d.index)
        out[name]=z.value.astype(float)
        out[name+"_date"]=z[when]
        out[name+"_device"]=z.device
    return pd.DataFrame(out,index=d.index)


def calendar(d):
    data={k:windows(d,t,k) for t,names in tables(d) for k in names}
    data.update({k:cgm_windows(d,k) for k in CGM})
    check(set(data)==set(PANEL) and len(data)==len(PANEL),"endpoint registry")
    for k,z in data.items():
        check(z.index.equals(d.index) and (z.diary.isna()|z.stool.notna()).all(),"calendar alignment")
        for p in PRE+("later",):
            check(np.array_equal(np.isfinite(z[p]),z[p+"_date"].notna()),"time-value link")
        if "late_"+k in d and k not in LAB:
            check(np.allclose(z.later,d["late_"+k].where(eligible(d)),equal_nan=True),"later replay "+k)
    return {k:data[k] for k in PANEL}


def summary(d,z):
    follow=z.later.notna()
    q=(z.later_date-d.gut_date).dt.days
    again=d.r_ordered.eq(True)&(z.later_date-d.r_gut_date).dt.days.ge(90)
    return dict(future=int(follow.sum()),nf=int(d.loc[follow,FAM].nunique()),
                past=int(z.stool.count()),pre=int(z.diary.count()),
                paired=int((follow&z.stool.notna()).sum()),strict=int((follow&z.diary.notna()).sum()),
                second_to_first_followup=int(again.sum()),
                days=q.quantile([.1,.5,.9]).tolist() if follow.sum()>=30 else [])


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=s.SAVETO/"checks.json"
    check(s.get(parent)["code"]==s.check_dirs(),"sweep")
    d=s.joined()
    cal=calendar(d)
    report={k:summary(d,z) for k,z in cal.items()}
    print("ORDERED",int(eligible(d).sum()),"fields",len(cal))
    print("name past future paired strict families lag")
    for k,r in report.items():
        print(k,*(r[i] for i in ("past","future","paired","strict","nf")),
              int(r["days"][1]) if r["days"] else "-")
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),eligible=int(eligible(d).sum()),counts=report))
    print("CALENDAR VERIFIED",sha(dest))


if __name__=="__main__":
    main()
