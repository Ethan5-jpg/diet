"""Find actual paired serum samples before imposing diary eligibility.

Read dates and exposure availability only, without ranking outcomes.
An independent history-based exposure can precede the first stool even
when the first food diary is absent. The raw dietary events are checked
separately. Hold all repeat-serum families out of every calibration fit.
    python -B profiles/serum_cohort.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_assay_dates as audit
import fiber_calendar as fc
import numpy as np
import pandas as pd
from inventory import (KEY, PID, FAM, PROJECT, RAW, WORK, check, date, raw,
                       read, samples, sha, shared, write)
from features import RELATED, HOST, FOOD, baseline
from phenotypes import AWAY

OUT=WORK/"serum_cohort"
FIRST="00_00_visit"
FORM=RAW/"lifestyle_and_environment/lifestyle_and_environment.parquet"
LINKS=PROJECT/"freeze/known_related_membership_TRE_ONLY.parquet"
EVENTS=RAW/"diet_logging/raw_diet_logging_events.parquet"
SOURCES=(FORM,LINKS,FOOD,EVENTS,shared("covariate_registry"),shared("sample_registry"),raw("lipid"))
FOODS=("vegetable_cooked","vegetable_raw","fruit_fresh","fruit_dried","bread","cereal")
TYPES=("bread","cereal")
STABLE="diet_major_change_5_years"
WEEKLY="diet_weekly_variation"
MIN_FOODS=4
PRE_DAYS=365
LAGS=(90,1095)


def fields(k):
    label={"vegetable_cooked":"cooked_vegetable","vegetable_raw":"vegetable_raw"}.get(k,k)
    return "diet_"+k+"_intake_number","diet_"+label+"_intake_choice"


def survey(people,stage=FIRST):
    cols=[z for k in FOODS for z in fields(k)]+["diet_"+k+"_type" for k in TYPES]
    x=read(FORM,KEY+["collection_date",STABLE,WEEKLY,*cols],people)
    x=x.loc[x.cohort.eq("10k")&x.research_stage.eq(stage)].copy()
    repeat=x.duplicated(PID,keep=False)
    y=x.loc[~repeat].set_index(PID).drop(columns=KEY[1:])
    y["question"]=date(y.pop("collection_date"))
    y=y.reindex(people.index)
    y["repeat_form"]=people.index.isin(x.loc[repeat,PID])
    y["nfood"]=quantities(y).notna().sum(axis=1)
    return y


def quantities(t,less=.5):
    ans={}
    for k in FOODS:
        main,choice=fields(k)
        v=t[main].astype(float)
        small=t[choice].eq(-10).fillna(False)
        valid=np.isfinite(v)&v.ge(0)
        # Never interpret unknown/refused codes as zero.
        w=v.where(valid&t[choice].isna())
        ans[k]=w.mask(~valid&small,less)
    return pd.DataFrame(ans,index=t.index)


def components(host,links):
    """Union both family keys, including paths via people outside the analysis."""
    ids=host.index.union(links.index)
    check(host.index.is_unique and links.index.is_unique,"family identity")
    parent=np.arange(len(ids))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    for table in (host,links):
        code=pd.factorize(table.reindex(ids))[0]
        seen={}
        for j,k in enumerate(code):
            if k>=0:
                r=seen.setdefault(k,j)
                parent[root(j)]=root(r)
    return pd.Series([root(i) for i in range(len(ids))],index=ids)


def family_map():
    c=baseline(read(shared("covariate_registry"),KEY+HOST)).set_index(PID,drop=False)
    z=read(LINKS,[PID,"cohort",FAM])
    z=z.loc[z.cohort.eq("10k")].drop_duplicates().set_index(PID)
    return c,components(c[RELATED],z[FAM])


def excluded(t,people,groups):
    lookup=groups.reindex(t.index)
    held=groups.reindex(people.index)
    check(lookup.notna().all() and held.notna().all(),"missing family")
    blocked=lookup.isin(held)
    # Preserve additional study-specific groupings as a final exclusion.
    return t[FAM].isin(t.loc[blocked,FAM])


def serum_dates():
    x=read(raw("lipid"),KEY+["collection_date"])
    x=x.loc[x.cohort.eq("10k")]
    def one(stage):
        t=x.loc[x.research_stage.eq(stage)]
        unique=t.loc[~t.duplicated(PID,keep=False)].set_index(PID)
        return date(unique.collection_date)
    return pd.DataFrame({"y0":one(FIRST),"y1":one(AWAY)}).dropna(subset=["y1"])


def clock(t):
    lead=(t.gut_date-t.question).dt.days
    lag=(t.y1-t.gut_date).dt.days
    paired=(t.y0<t.gut_date)&lag.between(*LAGS)
    valid=lead.between(1,PRE_DAYS)&t.nfood.ge(MIN_FOODS)&~t.repeat_form
    return dict(paired=paired,exposure=valid,ordered=paired&valid,
                before_blood=paired&valid&t.question.lt(t.y0))


def cohort():
    src,family=family_map()
    dates=serum_dates()
    t=src.reindex(dates.index).join(dates)
    check(t[PID].notna().all() and t[RELATED].notna().all() and t.age_calendar_years.notna().all()
          and t.sex_code.isin([0,1]).all(),"repeat covariates")
    t[FAM]=family.reindex(t.index)
    for stage,col in [(FIRST,"gut_date"),(AWAY,"gut2_date")]:
        people=t[KEY].reset_index(drop=True).assign(research_stage=stage)
        records=samples(people)
        t[col]=records.loc[records.site.eq("gut")].set_index(PID).mdate
    t=t.join(survey(t))
    return t,family


def event_coverage(t):
    x=read(EVENTS,KEY+["collection_date","calories_kcal","dietary_fiber_g"],t)
    x=x.loc[x.cohort.eq("10k")].copy()
    x["day"]=date(x.collection_date)
    valid=x.day.lt(x[PID].map(t.gut_date))
    y=x.loc[valid&x.calories_kcal.gt(0)&x.dietary_fiber_g.ge(0)]
    daily=y.groupby([PID,"day"]).calories_kcal.sum()
    return dict(raw=int(x.loc[valid,PID].nunique()),
                three_days=int(daily.between(500,4000).groupby(level=0).sum().ge(3).sum()))


def describe(t,family):
    d=s.joined()
    eligible=fc.eligible(d)
    ban=excluded(d,t,family)
    donors=d.loc[~ban&eligible&d.role.eq("discovery")]
    check(not donors.index.isin(t.index).any(),"training overlap")
    ok=clock(t)
    valid=t.loc[ok["ordered"]]
    intervals=(valid.gut_date-valid.question,valid.gut_date-valid.y0,valid.y1-valid.gut_date)
    return dict(repeated=len(t),families=int(t[FAM].nunique()),previous=int(t.y0.notna().sum()),
                original=int(t.index.isin(d.index[eligible]).sum()),
                stools=int(t.gut_date.notna().sum()),survey_gut=int((t.question.notna()&t.gut_date.notna()).sum()),
                second_stool=int(valid.gut2_date.gt(valid.y1).sum()),
                training=len(donors),ordered_families=int(valid[FAM].nunique()),events=event_coverage(t),
                days=[v.dt.days.quantile([.25,.5,.75]).tolist() for v in intervals],
                **{k:int(v.sum()) for k,v in ok.items()})


def locked():
    s.check_dirs()
    obj=s.get(OUT/"estimates.json")
    check(obj["code"]==sha(Path(__file__)) and obj["sources"]==[sha(p) for p in SOURCES],
          "questionnaire or source change")
    t,family=cohort()
    check(int(clock(t)["ordered"].sum())==obj["counts"]["ordered"],"calendar replay")
    return t,family


def main():
    os.umask(0o077)
    s.check_dirs()
    check(not OUT.exists(),"new workspace required")
    parent=audit.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(audit.__file__)),"dated assays")
    t,family=cohort()
    counts=describe(t,family)
    print("CALENDAR",[(k,v) for k,v in counts.items() if k not in ("original","events","days")])
    print("DAYS",counts["days"])
    print("DIARY BELOW 10",counts["original"]<10,counts["events"]["three_days"]<10)
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),sources=[sha(p) for p in SOURCES],counts=counts))
    print("SERUM CALENDAR VERIFIED",sha(dest))


if __name__=="__main__":
    main()
