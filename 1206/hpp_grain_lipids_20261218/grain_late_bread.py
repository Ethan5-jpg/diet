"""Smaller retrospective bread checks on all available paired and late assays.

Use a reduced adjustment set for 51-58 paired people. Retain the original
60-person minimum in the main analysis. Date of the late diary relative
to blood is described; this cannot establish a prospective food path.
"""
import gbase as g
import gassay as u
import gserum as a
import gproxy as z
import grain_actual as act
from gbase import p,check
import numpy as np

NAMES=("allbread","bread","wholebread","grain_minus_veg","nonpotato_minus_veg")
KEYS=("pce_38:5","fa_22:0_behenic_acid","fa_18:1")


def contrasts(c,h,x,m,r,y,paired):
    if paired:
        return act.estimates(c,h,x,m,r,"bread",y)
    # No initial lipid term for later-only models.
    z=p.io.dosage(y)
    q=p.io.dosage(x)
    v=p.io.dosage(m)
    f=p.zscore(r[:,1])
    rows={}
    for tag,t in (("report",q),("diary",z)):
        b,u,_=act.r.delete(np.c_[c,v,t],v*t[:,None],f,h)
        rows[tag]={tag+"_"+j:p.st.interval(b[i],u[:,i]) for i,j in enumerate(g.SPECIES)}
    return rows


def main():
    g.prepare()
    old=g.result("grain_actual")
    v=a.inputs()
    t,obs,info=z.cohort_late(v)
    check(info==old["info"],"same late reports")
    raw=u.readings(t,KEYS)
    x=v["x"].loc[t.index,"bread"].to_numpy(float)
    pos=v["t"].index.get_indexer(t.index)
    m=v["logs"][pos]
    q=g.rec.summaries(t,g.rec.da.daily(t))
    days=np.c_[q.days,np.log(q.kcal),(q.start-t.y1).dt.days]
    rows={}
    tests=[]
    for key,y in raw.items():
        for method,ctl in [("paired",v["basic"]),("all",v["basic"]),("all_full",v["c"])]:
            bound=method=="paired"
            ok=np.isfinite(y).all(1) if bound else np.isfinite(y[:,1])
            ok&=np.isfinite(x)
            if ok.sum()<45:
                continue
            c=np.c_[ctl[pos][ok],days[ok]]
            h=p.groups(t.loc[ok,g.FAM])
            for name in NAMES:
                d=obs[name].to_numpy(float)[ok]
                if (d!=0).sum()<10:
                    continue
                res=contrasts(c,h,x[ok],m[ok],y[ok],d,bound)
                label=key+"|"+method+"|"+name
                rows[label]=dict(n=len(d),fit=res)
                tests.extend(res["diary"].values())
    print("FAMILY",a.correct(tests,len(KEYS)*len(NAMES)*6))
    for key,z0 in rows.items():
        f=z0["fit"]
        if key.startswith("pce_") or key.endswith("|allbread") or min(k["p"] for k in f["diary"].values())<.05:
            print("LATE",key,z0["n"],g.show(*[f[t][t+"_"+j][k] for t in ("report","diary")
                  for j in g.SPECIES for k in ("beta","p")]))
    g.write(__file__,rows,["grain_actual"])


if __name__=="__main__":
    main()
