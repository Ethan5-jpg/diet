"""Independently assigned households for the expanded diary panel."""
import gbase as g
import gfood as f
import glabels as l
import gsplit as s
from gbase import p,PID,FAM,check
import numpy as np
import pandas as pd


def other_families(pair):
    v,family=g.rec.da.cohort()
    outside=p.co.serum_dates().index.union(pair.index)
    check(family.reindex(outside).notna().all(),"holdouts")
    u=v.loc[~v[FAM].isin(family.loc[outside])].copy()
    d=l.first_eligible(u,g.rec.da.daily(u))
    t=u.loc[u.index.isin(d[PID])].copy()
    check(not set(t[FAM])&set(family.loc[outside]),"no linked households")
    c=l.design(t,d,t.gut_date)
    return t,d,p.groups(t[FAM]),c


def load(t,d,short=False):
    chunks=[]
    for start in range(0,len(t),640):
        a=t.iloc[start:start+640]
        days=d.loc[d[PID].isin(a.index)]
        chunks.append(f.read_events(a,days))
    return pd.concat(chunks,ignore_index=True)


def family_panels():
    pair,gid,c,days,(m0,m1),raw,names=s.two_visits()
    yield "pair",pair,gid,c,days,(m0,m1),raw,names
    t,d,h,z=other_families(pair)
    ab,idx=p.pa.sf.stool(t,names)
    check(idx.equals(t.index),"baseline stool")
    yield "independent",t,h,z,(d,),(g.logeb(ab,names),),(ab,),names


def survey_sources(t,d,ev):
    # Retain original and alternative meanings for every comparison.
    base=pd.DataFrame(s.matrix(t,d,ev,tuple(g.OFFICIAL))[0],
                      index=t.index,columns=["veg",*g.OFFICIAL,*s.FIXED])
    x=pd.DataFrame(l.build(t,d,ev)[0],index=t.index,columns=["veg",*l.NAMES,*s.FIXED])
    base["allgrain"]=base[list(g.OFFICIAL)].sum(1)
    base["grain_minus_veg"]=(base.allgrain-base.veg)/2
    base["allbread"]=base.wholebread+base.bread
    base["whole_minus_bread"]=(base.wholebread-base.bread)/2
    base["oats_granola"]=x.oats+x.granola
    base["breakfast"]=x.oats+x.granola+x.cereal_other
    base["whole_or_rye"]=x.rye+x.whole_form+x.whole_loaf
    base["nonpotato"]=base.allgrain-x.potato
    base["nonpotato_minus_veg"]=(base.nonpotato-base.veg)/2
    check(np.allclose(base.allbread,x[list(l.BREAD)].sum(1)),"bread definition")
    return base.join(x[list(l.NAMES)])
