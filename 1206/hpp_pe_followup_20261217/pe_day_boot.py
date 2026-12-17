"""Joint sensitivity to household composition and food-day sampling.

Analyze cooked portions and diary vegetable fiber on exactly the same rows.
The second analysis uses only post-blood, pre-second-stool days. Report the
difference between the two measures as well as the signed average across
measures. Resampling households and then days adds disruption to the sampled
diaries. It is a sensitivity exercise, not measurement-error correction.
"""
import pe_core as p
import pe_stats as st
import pe_cooked as ck
import pe_vegetable as veg
import pe_flank as flank
import serum_refit as boot
import numpy as np
from inventory import PID,check
from paths import orthogonal

DRAWS=1999
SEED=413159


def daily(r,window):
    q=veg.daily(r.t,p.co.AWAY)
    cook=np.log1p(ck.codes(r.t)[ck.COOK])
    if window=="between":
        a=q[PID].map(r.t.y1)
        b=q[PID].map(r.t.gut2_date)
        q=q.loc[q.date.gt(a)&q.date.lt(b)]
    h=veg.means(r.t,q)
    use=h.days.ge(3).to_numpy()&np.isfinite(cook)
    axes=[r.raw[r.sel]]
    if window=="between":
        axes.append(flank.late(r))
        use&=np.isfinite(axes[-1]).all(1)
    values={i:g.vf.to_numpy(float) for i,g in q.groupby(PID)}
    days=[values[i] for i in r.t.index[use]]
    check(np.allclose([w.mean() for w in days],h.loc[use,"fiber"]),"per-day alignment")
    markers=np.column_stack([np.log1p(v[use].sum(1)/.0001) for v in axes])
    return days,cook[use],markers,r.c[use],r.d[use],p.groups(r.g[use]),r.y[use]


def estimates(q,x,d,z,y):
    x=p.io.dosage(x)
    z=p.io.dosage(z)
    mat=np.c_[x,x*d,z,z*d,x*z,x*z*d,y]
    mat-=q@(q.T@mat)
    b,_,rank,_=np.linalg.lstsq(mat[:,:6],mat[:,6],rcond=1.e-10)
    check(rank==6,"rank")
    return b[-1]


def evaluate(data,rng=None,resample=False):
    days,cook,z,c,d,g,pair=data
    ix,=boot.indices([g],rng)
    x=cook[ix]
    if resample:
        w=np.array([rng.choice(days[i],size=len(days[i])).mean() for i in ix])
    else:
        w=np.array([days[i].mean() for i in ix])
    y=p.scaled(pair[ix])
    m=d[ix]
    out={}
    for k in ("change","conditioned"):
        q=orthogonal(np.c_[p.precov(c[ix],m,y,k),m])
        target=p.series(y)[k]
        for j,axis in enumerate(z[ix].T):
            label=k+"."+str(j)+"."
            a,b=[estimates(q,v,m,axis,target) for v in (x,w)]
            out[label+"cooked"]=a
            out[label+"diary"]=b
            out[label+"difference"]=b-a
            out[label+"average"]=(a+b)/2.
            if j>0:
                for key in ("cooked","diary"):
                    out[label+key+"_late_minus_early"]=out[label+key]-out[k+".0."+key]
    return out


def compare(data):
    point=evaluate(data)
    names=list(point)
    obs=np.array(list(point.values()))
    out={}
    for flag,label in enumerate(("family","days")):
        samples=[]
        for i in range(DRAWS):
            rng=np.random.default_rng(np.random.SeedSequence([SEED,i]))
            v=evaluate(data,rng,bool(flag))
            samples.append([v[k] for k in names])
        rows=st.summarize(np.array(samples),obs,names)
        out[label]=rows
    return out


def main():
    p.prepare()
    m=p.result("pe_flank_food")
    v=p.result("pe_vegetable")
    r=p.cohort()
    results={}
    for name in ("all","between"):
        data=daily(r,name)
        print("SAMPLE",name,len(data[0]),flush=True)
        row=compare(data)
        results[name]=row
        if name=="between":
            check(len(data[0])==m["calendar"]["matched"],"paired people")
            a=m["matched"]["change.triad"]["10"]["gap"]["beta"]
        else:
            a=v["rows"]["cooked"]["change"]["diary"]["beta"]
        check(np.isclose(row["days"]["change.0.diary"]["beta"],a),"linked effects")
        for key,h in row["family"].items():
            b=row["days"][key]
            print(name,key,p.nums(h["beta"],*h["ci"],*h["sim"],*b["ci"],*b["sim"]),flush=True)
    p.write(__file__,dict(results=results,draws=DRAWS,seed=SEED),["pe_flank_food","pe_vegetable"])


if __name__=="__main__":
    main()
