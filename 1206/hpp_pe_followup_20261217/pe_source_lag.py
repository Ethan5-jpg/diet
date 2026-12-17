"""Compare equal grams of fiber across food sources in actual pre-stool diaries.

Measure grams per 1000 kcal before combining days. Fit vegetable fiber and
all other fiber jointly. Their difference compares equal amounts at fixed
total fiber. Repeat with five disjoint sources to localize patterns. Separate
households with one ordered pre-stool window are a first-leg comparison,
not a separate repeated-PE cohort.
"""
import pe_core as p
import pe_records as rec
import pe_sources as src
import pe_reference as ref
import pe_calibration as cal
import pe_longitudinal as ln
import numpy as np
from inventory import check,FAM,PID

DETAIL=("veg","fruit","pulses_nuts","grains_bread","remainder")
BROAD=("veg","other","veg_minus_other")


def components(table,total):
    def part(*names):
        return table[["fiber_"+n for n in names]].sum(axis=1,skipna=False).to_numpy(float)
    x=np.c_[part("veg"),part("fruit"),part("pulse","nuts"),part("whole","bread","grains"),
            part("preserved","sweet","remaining")]
    check(np.isfinite(x).all() and np.allclose(x.sum(1),total),"all fiber accounted for")
    return x


def extract(t,days,total):
    events=rec.events(t,days)
    a=components(src.source_table(t,days,events),total)
    check(np.allclose(days.groupby(PID).density.mean().reindex(t.index),total),"same windows")
    return a


def visit_data():
    t,q,g,c,dy=ln.paired()
    days=rec.da.daily(t)
    x=[]
    for stage,col in ((p.co.FIRST,"fiber"),(p.co.AWAY,"r_fiber")):
        u=days.loc[days.research_stage.eq(stage)]
        x.append(extract(t,u,t[col].to_numpy(float)))
    a=p.io.s.joined()
    ab,taxa=p.io.s.abundance(a)
    check(t.index.isin(a.index).all(),"matched")
    k=p.panel_indices(taxa)
    m0=np.log1p(ab[a.index.get_indexer(t.index)][:,k]/.0001)
    m1=np.log1p(ln.sh.track.second(t,taxa)[:,k]/.0001)
    check(np.allclose(p.io.dosage(m1-m0),dy[:,3:]),"marker change")
    return c,g,x[0],x[1],m0,m1,t.role.eq("reserved").to_numpy(bool)


def comparison():
    r=p.cohort()
    v=ref.panel(r)
    v=v.loc[cal.independent(r,v)]
    check(len(v)==989 and v[FAM].nunique()==914,"separate reference")
    c=np.c_[cal.controls(v),v.changed,p.io.dosage(v.PE.to_numpy(float))]
    days=rec.da.daily(v)
    x=extract(v,days.loc[ref.eligible(v,days)],v.log_density.to_numpy(float))
    check(np.allclose(x[:,0],v.log_fiber) and np.allclose(x[:,1:].sum(1),v.log_other),
          "vegetable identity")
    return c,p.groups(v[FAM]),x,v[list(p.LABELS)].to_numpy(float)


def expand(x,detail):
    return x if detail else np.c_[x[:,0],x[:,1:].sum(1)]


def slopes(c,g,x,y,earlier=None,initial=None,cap=False,detail=False):
    e=expand(x,detail)
    adjust=c
    if earlier is not None:
        prev=expand(earlier,detail)
        adjust=np.c_[c,p.clipped(prev) if cap else prev]
    if cap:
        e=p.clipped(e)
    labels=DETAIL if detail else BROAD
    unit=np.eye(e.shape[1])
    if not detail:
        unit=np.vstack([unit,unit[0]-unit[1]])
    result={}
    for j,name in enumerate(p.LABELS):
        a=adjust if initial is None else np.c_[adjust,p.io.dosage(initial[:,j])]
        b,u,*_=p.st.fit(a,e,p.io.dosage(y[:,j]),g)
        for food,w in zip(labels,unit,strict=True):
            result[name+"."+food]=p.st.interval(w@b,u@w)
        if not detail:
            check(np.isclose((unit[2]@b),p.st.fit(a,np.c_[e[:,0],e.sum(1)],p.io.dosage(y[:,j]),g)[0][0]),
                  "fixed total fiber substitution")
    return result


def main():
    p.prepare()
    p.result("pe_lag")
    p.result("pe_calibration")
    p.result("pe_sources")
    c,g,x0,x1,m0,m1,keep=visit_data()
    print("TWO",len(g),int(g.max()+1),int(keep.sum()),flush=True)
    h,j,x2,m2=comparison()
    print("ONE",len(j),int(j.max()+1),flush=True)
    data={}
    for name,detail,cap in (("broad",False,False),("five",True,False),("clipped",False,True)):
        out={}
        for tag,args in (("recent",(c,g,x1,m1,x0,m0)),("delta",(c,g,x1-x0,m1-m0)),
                         ("single",(h,j,x2,m2)),("reserved",(c[keep],p.groups(g[keep]),
                            x1[keep],m1[keep],x0[keep],m0[keep]))):
            fit=slopes(*args,detail=detail,cap=cap)
            out.update({tag+"."+k:a for k,a in fit.items()})
        p.st.correct(list(out.values()),"holm")
        data[name]=out
        print("FAMILY",name,len(out),sum(a["holm"]<.05 for a in out.values()))
        for key,a in out.items():
            if a["p"]<.05 or (name=="broad" and ".bromii." not in key):
                print("SOURCE",name,key,p.nums(a["beta"],*a["ci"],a["p"],a["holm"]))
    means=[x.mean(0).tolist() for x in (x0,x1,x2)]
    print("MEANS",*[p.nums(*u) for u in means])
    p.write(__file__,dict(result=data,means=means,n=[len(g),len(j),int(keep.sum())]),
            ["pe_lag","pe_calibration","pe_sources"])


if __name__=="__main__":
    main()
