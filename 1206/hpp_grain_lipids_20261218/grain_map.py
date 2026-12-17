"""Pre-analysis mapping and visit audit without examining lipid concentrations."""
import gbase as g
import gfood as f
from gbase import p,PID,KEY,read,raw,date,check
import numpy as np
import pandas as pd


def dictionary(t):
    meta=pd.read_csv(p.META,dtype=str).set_index("tabular_field_name")
    table=pd.read_csv(p.MAP,dtype=str)
    out={}
    a=p.co.survey(t)
    scores=p.ex.predictors(a)
    for group,levels in p.ex.CODES.items():
        key="diet_"+group+"_type"
        row=meta.loc[key]
        code=str(row.iloc[-1]).strip()
        choices={str(r.coding).strip():str(r.english).strip() for r in
                 table.loc[table.code_number.eq(code)].itertuples()}
        w=scores[[group+str(i) for i in levels]]
        main=p.co.fields(group)[0]
        info={str(j):[choices.get(str(j),"?"),g.count(w[group+str(j)]>0)] for j in levels}
        out[group]=dict(type=str(row.description_string),code=code,items=info,
                        quantity=str(meta.loc[main].description_string),
                        valid=g.count(scores[group].notna()),multiple=g.count(w.sum(axis=1)>1),
                        positive=g.count(scores[group].gt(0)))
        print("FORM",group,out[group],flush=True)
    return out


def clock(t,days,blood):
    a=blood.loc[blood.cohort.eq("10k")].copy()
    a["lag"]=(date(a.collection_date)-a[PID].map(t.gut_date)).dt.days
    q=days.loc[days.lag.between(-365,-1)].groupby(PID).date.nunique().reindex(t.index,fill_value=0)
    result={}
    for name,b in [("any_visit",a),*list(a.groupby("research_stage"))]:
        if b[PID].nunique()<10:
            continue
        row={}
        for k,mask in (("any",b.lag.notna()),("prior",b.lag.lt(0)),("after",b.lag.gt(0)),
                ("90d",b.lag.between(*p.co.LAGS)),("3y_plus",b.lag.gt(1095))):
            sel=t.index.isin(b.loc[mask,PID])
            row[k]=[g.count(sel),g.count(sel&q.ge(1)),g.count(sel&q.ge(3))]
        result[str(name)]=row
        print("DATES",name,row,flush=True)
    return result


def main():
    g.prepare()
    t,_=g.rec.da.cohort()
    days=g.rec.da.daily(t)
    blood=read(raw("lipid"),KEY+["collection_date"],t)
    dates=clock(t,days,blood)
    r=p.cohort()
    forms=dictionary(r.all)
    cats,counts=p.cs.panels(r.all,r.waves,r.recipe)
    avail={k:g.count(np.isfinite(v).all(axis=1)) for k,v in cats.items()}
    print("LIPID",len(r.all),len(r.recipe[0]),counts,avail,flush=True)
    frames=[]
    n=0
    families=set()
    for key,v,u,when,family,_ in g.panel.panels(r):
        check(not families.intersection(family),"disjoint families")
        families.update(family)
        ev=f.read_events(v,u)
        frames.append(f.grain_rows(ev,u))
        n+=len(v)
        print("DAYS",key,len(v),len(u),flush=True)
    y=pd.concat(frames,ignore_index=True)
    check(n==1753,"diary population")
    desc={col:f.profile(y,col,n) for col in ("full","short")}
    for col,rows in desc.items():
        for tag,z in rows.items():
            print("MAP",col,tag,z["n"],round(z["density"],4),
                  *[k+"="+str(m)+"/"+str(round(x,1)) for k,(m,x) in z["terms"].items() if x>=1])
    g.write(__file__,dict(dates=dates,forms=forms,diaries=desc,n=n,availability=avail,
                          counts={str(k):int(v) for k,v in counts.items()},
                          dictionary=g.sha(p.META),options=g.sha(p.MAP)))


if __name__=="__main__":
    main()
