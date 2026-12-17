"""Equal-gram contrasts between grains/bread and vegetables in real diaries.

A post hoc check motivated by pe_source_lag. Hold all other sources fixed.
Repeat the full component regression in families with single or repeated
pre-stool diaries. Check the three disjoint grain categories, different
abundance definitions, different day groups, history and validation roles.
"""
import pe_core as p
import pe_stats as st
import pe_longitudinal as ln
import pe_calibration as cal
import pe_reference as ref
import pe_sources as src
import pe_records as rec
import numpy as np
from inventory import FAM,PID,DAY,check

MAIN=(*p.LABELS,"triad","E_over_B")
PIECES=("whole","bread","other_grain")


def partition(t,days,reference):
    a=days.sort_values([PID,"date"])
    ev=rec.events(t,a)
    code=src.categorize(ev.category,src.GROUPS)
    u=ev.groupby(DAY+[code.rename("source")]).fiber.sum().unstack(fill_value=0.)
    v=a.set_index(DAY)
    u=u.reindex(index=v.index,columns=[*src.GROUPS,"remaining"],fill_value=0.)
    check(np.allclose(u.sum(1),v.fiber_g),"all event fibers")
    w=u.div(v.energy_kcal,axis=0)*1000.
    q=w[["veg","whole","bread","grains","fruit"]].copy()
    q["pulses_nuts"]=w.pulse+w.nuts
    q["remainder"]=w.sweet+w.preserved+w.remaining
    odd=q.groupby(level=PID).cumcount()%2==0
    out=[x.groupby(level=PID).mean().reindex(t.index).to_numpy(float)
         for x in (q,q.loc[odd],q.loc[~odd])]
    check(np.allclose(out[0].sum(1),reference) and np.isfinite(out).all(),"diary windows")
    return out


def broad(x):
    return np.c_[x[:,0],x[:,1:4].sum(1),x[:,4:]]


def three(x):
    return np.c_[x[:,0],x[:,1:4].sum(1),x[:,4:].sum(1)]


def markers(a,k):
    u=np.log1p(a[:,k]/.0001)
    clr=u-np.log1p(a/.0001).mean(1,keepdims=True)
    return np.c_[u,np.log1p(a[:,k].sum(1)/.0001),u[:,2]-u[:,1],clr[:,1:],a[:,k[2]]]


def compare(c,x,y,g,weights):
    b,inf,*_=p.st.fit(c,x,p.io.dosage(y),p.groups(g))
    return {name:p.st.interval(b@w,inf@w) for name,w in weights.items()}


def run(c,g,x,m,old=None,pre=None):
    detail=old is not None
    z=broad(x)
    eye=np.eye(z.shape[1])
    a=np.eye(x.shape[1])
    rows={}
    parts={}
    for j,key in enumerate(MAIN):
        u=c
        if detail:
            u=np.c_[c,broad(old),p.io.dosage(pre[:,j])]
        h=compare(u,z,m[:,j],g,dict(swap=eye[1]-eye[0]))
        rows[key]=h["swap"]
        if key not in ("adolescentis","rectale"):
            continue
        adjust=np.c_[c,old,p.io.dosage(pre[:,j])] if detail else c
        contrasts={k:a[i+1] for i,k in enumerate(PIECES)}
        contrasts.update(whole_bread=a[1]-a[2],whole_other=a[1]-a[3],bread_other=a[2]-a[3])
        f=compare(adjust,x,m[:,j],g,contrasts)
        parts.update({key+"."+n:r for n,r in f.items()})
    return rows,parts


def sensitivity(c,g,x,m,old=None,pre=None):
    z=broad(x)
    eye=np.eye(z.shape[1])
    rows={}
    for j,label in ((1,"B"),(2,"E"),(5,"clrB"),(6,"clrE"),(7,"rawE")):
        a=c if old is None else np.c_[c,broad(old),p.io.dosage(pre[:,j])]
        rows[label]=compare(a,z,m[:,j],g,dict(swap=eye[1]-eye[0]))["swap"]
    return rows


def history(c,g,x,m,old,pre,d):
    # Equivalent to two-source effects at fixed total. The grain variable
    # is increased while its sum with vegetables remains fixed.
    z=broad(x)
    y=np.c_[z[:,0]+z[:,1],z[:,2:],broad(old)]
    a=np.c_[c,y,y*d[:,None]]
    rows={}
    for j,label in ((1,"B"),(2,"E")):
        m0=p.io.dosage(pre[:,j])
        b,u,*_=p.st.fit(np.c_[a,m0,m0*d,d],np.c_[z[:,1],z[:,1]*d],p.io.dosage(m[:,j]),p.groups(g))
        rows[label]=dict(**p.st.interval(b[1],u[:,1]),no=float(b[0]),yes=float(b.sum()))
    return rows


def main():
    p.prepare()
    prior=p.result("pe_source_lag")["result"]["five"]
    t,q,g,c,dy=ln.paired()
    valid,_,d=ln.history(t,q)
    days=rec.da.daily(t)
    v,w=[partition(t,days.loc[days.research_stage.eq(s)],t[k].to_numpy(float))
         for s,k in ((p.co.FIRST,"fiber"),(p.co.AWAY,"r_fiber"))]
    x0,x1=v[0],w[0]
    a=p.io.s.joined()
    ab,names=p.io.s.abundance(a)
    k=p.panel_indices(names)
    m0=markers(ab[a.index.get_indexer(t.index)],k)
    m1=markers(ln.sh.track.second(t,names),k)
    check(np.allclose(p.io.dosage(m1[:,:3]-m0[:,:3]),dy[:,3:]),"changes")
    print("PAIRS",len(t),flush=True)
    r=p.cohort()
    s=ref.panel(r)
    s=s.loc[cal.independent(r,s)]
    h=np.c_[cal.controls(s),s.changed,p.io.dosage(s.PE.to_numpy(float))]
    b=p.groups(s[FAM])
    logs=rec.da.daily(s)
    xv=partition(s,logs.loc[ref.eligible(s,logs)],s.log_density.to_numpy(float))[0]
    ab,ids=p.pa.sf.stool(s,r.parts[6])
    mv=markers(ab,p.panel_indices(r.parts[6]))
    check(ids.equals(s.index) and np.allclose(mv[:,:3],s[list(p.LABELS)]),"reference stool")
    result=dict(primary={},component={},checks={},history={})
    def add(group,tag,rows,n):
        for key,row in rows.items():
            result[group][tag+"."+key]=dict(**row,n=int(n))
    for tag,args in (("recent",(c,g,x1,m1,x0,m0)),("delta",(c,g,x1-x0,m1-m0)),
                     ("single",(h,b,xv,mv))):
        total,parts=run(*args)
        for key in p.LABELS:
            check(np.isclose(total[key]["beta"],prior[tag+"."+key+".grains_bread"]["beta"]-
                prior[tag+"."+key+".veg"]["beta"]),"equal unit contrast")
        add("primary",tag,total,len(args[1]))
        add("component",tag,parts,len(args[1]))
        add("checks",tag,sensitivity(*args),len(args[1]))
    mask=(t.days.ge(6)&t.r_days.ge(6)).to_numpy()
    for name,i in (("six",0),("odd",1),("even",2)):
        add("checks",name,sensitivity(c[mask],g[mask],w[i][mask],m1[mask],
            v[i][mask],m0[mask]),mask.sum())
    for name,use in (("reserved",t.role.eq("reserved").to_numpy()),
            ("other",t.role.ne("reserved").to_numpy()),("detected",(m0[:,2]>0)&(m1[:,2]>0))):
        add("checks",name,sensitivity(c[use],g[use],x1[use],m1[use],x0[use],m0[use]),use.sum())
    add("checks","less",sensitivity(c[:,:-4],g,x1,m1,x0,m0),len(g))
    add("history","recent",history(c[valid],g[valid],x1[valid],m1[valid],x0[valid],
        m0[valid],d[valid]),valid.sum())
    for group,items in result.items():
        p.st.correct(list(items.values()),"holm")
        print("GROUP",group,len(items),sum(z["holm"]<.05 for z in items.values()))
        for label,z in items.items():
            if (group in ("primary","history") or z["holm"]<.05 or
                (group=="checks" and label.endswith(".E")) or
                (group=="component" and label.split(".")[-1] in PIECES)):
                print(group,label,z["n"],p.nums(z["beta"],*z["ci"],z["p"],z["holm"],
                      *([z["no"],z["yes"]] if "yes" in z else [])))
    p.write(__file__,result,["pe_source_lag"])


if __name__=="__main__":
    main()
