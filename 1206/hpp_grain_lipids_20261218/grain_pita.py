"""Separate energy and fiber contrasts within pita and flatbreads.

Repeat after excluding consumers of the most common recorded products,
using only named pita, excluding mixed entries and including whole-grain
forms. No product, family or person identifier leaves this analysis.
"""
import gbase as g
import gcohort as h
import gfood as f
import glabels as l
import gfiner as d
import gportions as u
import gserum as a
from gbase import p,check,PID,DAY
import numpy as np


def collapse(t,v,idx):
    group=v.loc[idx]
    w=group.groupby(PID)[["value","portion"]].sum()
    w["freq"]=group.loc[group.kcal.gt(0)].drop_duplicates(DAY).groupby(PID).freq.sum()
    return w.reindex(t.index).fillna(0.).to_numpy(float)


def portions(t,days,ev):
    x=l.build(t,days,ev)[0]
    v=f.grain_rows(ev,days)
    v["portion"]=10*v.kcal/(v.energy_kcal*v.n)
    v["freq"]=1./v.n
    lab,z=d.derive(v)
    broad=lab.eq("flat")
    allbread=lab.isin(l.BREAD)
    strict=broad&z.pita
    mixed=strict&~z.mixed
    shorter=broad&v.short.str.contains(d.RULES["pita"],na=False)
    other=allbread&z.pita
    out={key:collapse(t,v,idx) for key,idx in dict(flat=broad,pita=strict,
         simple=mixed,short=shorter,all_pita=other,not_pita=broad&~z.pita).items()}
    check(np.allclose(out["flat"][:,0],out["pita"][:,0]+out["not_pita"][:,0]),"form split")
    top=v.loc[strict].groupby("full").portion.sum().sort_values(ascending=False,kind="stable")
    omit={k:~t.index.isin(v.loc[strict&v.full.isin(top.index[:k]),PID]) for k in (1,3)}
    info={}
    for key,idx in [("flat",broad),("pita",strict),("all_pita",other)]:
        q=v.loc[idx&v.kcal.gt(0)]
        counts=q.full.value_counts()
        if q[PID].nunique()>=30:
            w=q.groupby("full").portion.sum()
            info[key]=dict(top_energy=[float(w.nlargest(j).sum()/w.sum()) for j in (1,3)],
                 foods=g.count(counts.gt(0)),n=q[PID].nunique(),
                 density=np.quantile(100*q.fiber/q.kcal,[.1,.5,.9]).tolist())
            info[key]["n"]=int(info[key]["n"])
    return x,out,omit,info


def remaining(x,key,v):
    if key=="all_pita":
        w=x[:,1:1+len(l.BREAD)].sum(1)
        return np.c_[x[:,0],x[:,1+len(l.BREAD):],w-v]
    j=l.NAMES.index("flat")+1
    return np.c_[np.delete(x,j,axis=1),x[:,j]-v] if key!="flat" else np.delete(x,j,axis=1)


def run(c,gid,x,w,y,omit,first=None):
    out={}
    for key,mat in w.items():
        v,k,days=mat.T
        used=(np.abs(v)+np.abs(k))>1.e-10
        ctl=np.c_[c,remaining(x,key,v)]
        if first is not None:
            ctl=np.c_[ctl,first[key]]
        defs={"fixed":(np.ones(len(x),bool),np.c_[ctl,k])}
        if key=="pita":
            defs["days"]=(np.ones(len(x),bool),np.c_[ctl,k,days])
            defs["users"]=(used,np.c_[ctl,k])
            defs["bend"]=(np.ones(len(x),bool),np.c_[ctl,k,k*k])
            for j,idx in omit.items():
                defs["omit"+str(j)]=(idx,np.c_[ctl,k])
        for name,(idx,z) in defs.items():
            if (used&idx).sum()<30 or np.sum(idx)<z.shape[1]+18:
                continue
            fit=u.slope(z[idx],p.groups(gid[idx]),v[idx],y[idx])
            if fit:
                out[key+"."+name]=dict(n=int(idx.sum()),users=int((used&idx).sum()),**fit)
    return out


def main():
    g.prepare()
    old=g.result("grain_portions")["rows"]["independent"]["flat.pita"]["results"]["fixed_energy"]
    rows={}
    profiles={}
    for tag,t,gid,c,days,logs,raw,names in h.family_panels():
        x,w,omit,info=portions(t,days[-1],h.load(t,days[-1]))
        profiles[tag]=info
        y=p.io.dosage(logs[-1])
        if tag=="pair":
            x0,v,omit0,base=portions(t,days[0],h.load(t,days[0]))
            m=p.io.dosage(logs[0])
            rows["initial"]=run(l.design(t,days[0],t.gut_date),gid,x0,v,m,omit0)
            rows["recent"]=run(np.c_[c,x0,m],gid,x,w,y,omit,v)
            both={k:omit[k]&omit0[k] for k in omit}
            rows["delta"]=run(c,gid,x-x0,{k:q-v[k] for k,q in w.items()},p.io.dosage(logs[1]-logs[0]),both)
            rows["delay"]=run(np.c_[c,m],gid,x0,v,y,omit0)
        else:
            rows[tag]=run(c,gid,x,w,y,omit)
        print("DIARY",tag,info,flush=True)
    for name in g.SPECIES:
        check(np.isclose(rows["independent"]["pita.fixed"][name]["beta"],old[name]["beta"]),"original terms")
    tests=[r[k] for v in rows.values() for r in v.values() for k in g.SPECIES]
    print("FAMILY",a.correct(tests,2*len(rows)*11))
    for tag,items in rows.items():
        for key,row in items.items():
            if key.endswith("fixed") or tag=="independent" or row["B"]["p"]<.05:
                b=row["B"]
                print("PITA",tag,key,row["n"],row["users"],g.show(row["residual"],b["beta"],*b["ci"],b["p"],
                      b["holm"],*b["leave"],row["E"]["beta"],row["E"]["p"]))
    g.write(__file__,dict(rows=rows,profile=profiles),["grain_portions"])


if __name__=="__main__":
    main()
