"""Search for genuine prospective exposure windows around the first stool.

The original diary analysis required ALL included days before stool.
Enumerate also people outside that analysis. Require complete first-visit
days exclusively after stool, and examine the second diary before ANY
eligible later assay. Retain dates only for aggregated calendar checks.
"""
import study_io as io
import after_stool as a
import pandas as pd
import numpy as np
from inventory import KEY, PID, FAM, DAY, samples, read, date, check
from schedule_check import count
from serum_cohort import FOOD, FIRST, AWAY, family_map, serum_dates, fc


def cohort():
    h,fam=family_map()
    r=samples(h[KEY].reset_index(drop=True))
    h["gut_date"]=r.loc[r.site.eq("gut")].set_index(PID).mdate
    t=h.loc[h.gut_date.notna()&h.age_calendar_years.notna()&h.sex_code.isin([0,1])].copy()
    t[FAM]=fam.loc[t.index]
    return t,fam


def daily(t):
    rows=read(FOOD,DAY+["energy_eligible","fiber_eligible","energy_kcal","fiber_g"],t)
    keep=rows.cohort.eq("10k")&rows.research_stage.isin([FIRST,AWAY])&rows.energy_eligible&rows.fiber_eligible
    q=rows.loc[keep].copy()
    q["date"]=date(q.date)
    q["density"]=1000*q.fiber_g/q.energy_kcal
    q["lag"]=(q.date-q[PID].map(t.gut_date)).dt.days
    check(not q.duplicated(DAY).any() and q.energy_kcal.between(500,4000).all()
          and np.isfinite(q.density).all() and q.density.ge(0).all(),"eligible days")
    return q


def split(t,q,stage,lo,hi):
    v=q.loc[q.research_stage.eq(stage)&q.lag.between(lo,hi)]
    m=v.groupby(PID).agg(start=("date","min"),end=("date","max"),days=("date","size"),
                         fiber=("density","mean"),kcal=("energy_kcal","mean"))
    return m.loc[(m.end-m.start).dt.days.le(90)].reindex(t.index)


def tables(t):
    for z,names in fc.tables(t):
        for k in names:
            if k in ("tg","tg_hdl","nonhdl","fat_lean","nmr_total_tg","nmr_apob"):
                yield k,z.loc[np.isfinite(z[k])&z[k].gt(0),[PID,"date",k]]
    r=serum_dates().reindex(t.index)
    yield "serum",r[["y1"]].dropna().rename(columns={"y1":"date"}).reset_index()


def main():
    io.preflight()
    t,fam=cohort()
    q=daily(t)
    bands={"pre":(FIRST,-365,-1),"early":(FIRST,1,90),"late":(AWAY,1,1094)}
    windows={k:split(t,q,*v) for k,v in bands.items()}
    rows={}
    for name,d in windows.items():
        print("DAYS",name,*[count(d.days.ge(j)) for j in (1,3,6,10)],flush=True)
        rows[name]={"coverage":[count(d.days.ge(j)) for j in (1,3,6,10)]}
    for k,z in tables(t):
        lag=(z.date-z[PID].map(t.gut_date)).dt.days
        w=z.loc[lag.between(*a.co.LAGS)]
        past=t.index.isin(z.loc[lag.between(-730,-1),PID])
        for name,d in windows.items():
            delta=(w.date-w[PID].map(d.end)).dt.days
            any_end=t.index.isin(w.loc[delta.gt(0),PID])
            long=t.index.isin(w.loc[delta.ge(30),PID])
            valid=d.days.ge(3)&any_end
            row=dict(day1=count(d.days.ge(1)&any_end),day3=count(valid),paired=count(valid&past),
                     day6=count(d.days.ge(6)&any_end),lag30=count(valid&long),
                     both=count(valid&windows["pre"].days.ge(3)))
            # Serum dates list the repeat draw only.
            if k=="serum":
                row["paired"]=count(valid&serum_dates().y0.reindex(t.index).lt(t.gut_date))
            rows[name][k]=row
            print(k,name,*row.values())
    io.save(__file__,rows,["after_stool.py","panels.py","interaction_stats.py","schedule_check.py"],
            ["after_stool"])


if __name__=="__main__":
    main()
