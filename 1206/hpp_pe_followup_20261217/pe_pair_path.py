"""Indirect associations via R plus E using measured and calibrated diets.

A focused post hoc comparison with T in the same resamples. For the first
diet use paired-serum households only. The other models use nonoverlapping
reference households for the first slope and any calibration. No diary
collected after the follow-up blood draw is used to impute earlier intake.
"""
import pe_core as p
import pe_average as avg
import pe_grain_paths as grain
import pe_transport as tr
import pe_stats as st
import numpy as np
import serum_refit as boot
from inventory import check

DRAWS=1999
SEED=150034
SCENARIOS=("internal","cooked","swap","vegetable")
PRODUCTS=("common","average","gap","mod")


def compress(m):
    raw=np.expm1(m[:,1:])
    check(np.allclose(raw.sum(1),np.expm1(m[:,0])),"verify log sum")
    return np.c_[np.log1p(raw[:,0]+raw[:,2]),m[:,0]]


def fits(c,d,x,m,h,e,f,z,y):
    # The anchored and averaged quantities use the same interaction model.
    v,aa,bb=avg.slopes(c,d,x,m,h,e,f,z,y)
    a=grain.first(c,d,x,m)
    b=grain.second(h,e,f,z,y,["marker"])
    psi=tr.products(a,b,["marker"])
    center=psi["marker.stable.mid"]+e.mean()*psi["marker.gap.mid"]
    check(np.isclose(center,v["reference"][0]),"reference level")
    u=dict(common=float(v["common"][0]),average=float(v["average"][0]),
           gap=psi["marker.gap.mid"],mod=psi["marker.gap.mod"],
           a=float(aa[0]),b=float(bb[0]))
    return {k:float(q) for k,q in u.items()}


def evaluate(s,t,rng=None):
    i,=boot.indices([s["g"]],rng)
    j,=boot.indices([t["g"]],rng)
    allrows={}
    for mode in SCENARIOS:
        ask=mode in ("internal","cooked")
        a,b=tr.inputs(tr.select(s,i),tr.select(t,j),"cooked" if ask else mode)
        if mode=="internal":
            a=dict(b,c=np.c_[b["common"],b["c"]])
        m,z=tr.pair(compress(a["m"]),compress(b["m"]))
        if ask:
            x,f=tr.pair(a["q"][:,:1],b["q"][:,:1])
        elif mode=="swap":
            x=grain.measure(a["x"])
        else:
            x=a["x"]-a["x"].mean(0)
        for col,label in enumerate(("RE","T")):
            u=m[:,col:col+1]
            w=z[:,col:col+1]
            if not ask:
                _,f=tr.predict(a,dict(b,c=b["common"]),u,w,x)
            for key,trait in (("y","PE"),("y36","363")):
                pair=p.scaled(b[key])
                h=np.c_[b["common"],b["c"]]
                if key=="y36":
                    h=p.precov(h,b["d"],pair,"conditioned")
                c=h if mode=="internal" else a["c"]
                row=fits(c,a["d"],x,u,h,b["d"],f,w,pair[:,1])
                prefix=mode+"."+trait+"."
                allrows.update({prefix+label+"."+k:v for k,v in row.items()})
                if label=="T":
                    for k in PRODUCTS:
                        allrows[prefix+"diff."+k]=allrows[prefix+"RE."+k]-row[k]
    return allrows


def main():
    p.prepare()
    p.result("pe_pair_roles")
    ref=p.result("pe_average")["point"]
    s,t=avg.early.get(p.cohort(),False)
    for q in (s,t):
        q["q"]=q["q"][:,:6]
    check(np.isfinite(t["y36"]).all(),"same outcome sample")
    obs=evaluate(s,t)
    for mode in SCENARIOS[1:]:
        for trait in ("PE","363"):
            root=mode+"."+trait
            for k in ("common","average","a","b"):
                check(np.isclose(obs[root+".T."+k],ref[root+".triad."+k]),"same triad")
    names=list(obs)
    z=np.empty((DRAWS,len(names)))
    for i in range(DRAWS):
        h=evaluate(s,t,np.random.default_rng(np.random.SeedSequence([SEED,i])))
        z[i]=[h[k] for k in names]
        if (i+1)%400==0:
            print("DRAW",i+1,flush=True)
    def table(keys):
        return st.summarize(z[:,[names.index(k) for k in keys]],np.array([obs[k] for k in keys]),keys)
    mainrows=table([k for k in names if k.split(".")[-1] in PRODUCTS])
    legs=table([k for k in names if ".RE." in k and (k.endswith(".b") or
        k.endswith(".a") and (".PE." in k or k.startswith("internal.")))])
    for group,items in (("LEGS",legs),("IND",mainrows)):
        print("SCOPE",group,len(items),*[sum(v[a][0]*v[a][1]>0 for v in items.values())
                                       for a in ("ci","sim")])
        for k,v in items.items():
            if ".RE." in k or v["ci"][0]*v["ci"][1]>0:
                print(group,k,p.nums(v["beta"],*v["ci"],*v["sim"]))
    p.write(__file__,dict(point=obs,rows=mainrows,legs=legs,seed=SEED,draws=DRAWS),
            ["pe_pair_roles","pe_average"])


if __name__=="__main__":
    main()
