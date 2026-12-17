"""Propagate diary calibration and serum sampling uncertainty together.

Hold the post-screen choices fixed. Relearn all survey preprocessing and
ridge coefficients in unrelated resampled donor families. Then use only
baseline survey answers to predict the exposure in resampled serum families.
The 95 percent intervals do not adjust for phenotype or source selection.
"""
import gbase as g
import gserum as a
import gproxy as z
import gassay as u
import gmed as med
import gfocal as f
from gbase import p,check
import numpy as np

CASES=(("allbread","pce_38:5"),("bread","pce_38:5"),("wholebread","pce_38:5"),
       ("cereal_other","pc_40:8"),("granola","tag_43:1"),("granola","tag_60:11"),
       ("allbread","fa_18:1"),("oats","profile"),("wholebread","tag_52:7"))
DRAWS=2999
SEED=884225
REPORT=("E.ab","B.ab","E.interaction","B.interaction","E.index","B.index")


def estimates(v,x,ys,indices,sources):
    rows={}
    for k,key in CASES:
        ok=np.isfinite(ys[key][indices]).all(1)
        i=indices[ok]
        v0=med.paths(v["c"][i],x[i,sources.index(k)],v["logs"][i],ys[key][i],False)
        if v0 is None:
            continue
        rows[k+"|"+key]=[v0[j] for j in REPORT]
    return rows


def main():
    g.prepare()
    prior=g.result("grain_calibrated")["grid"]
    t,q,h,c,d=z.donor()
    v=a.inputs()
    check(not set(t[g.FAM])&set(v["family"]),"family split")
    sources=sorted({k for k,_ in CASES})
    labs=sorted({k for _,k in CASES}-{"profile"})
    response=d[sources].to_numpy(float)
    donor=z.features(q)
    serum=z.features(v["t"])
    values=u.readings(v["t"],labs)
    values["profile"]=v["classes"]["profile"]
    n=len(serum)
    x=z.predict(donor,response,serum)
    base=estimates(v,x,values,np.arange(n),sources)
    check(len(base)==len(CASES),"representative cases")
    jack={}
    for name,row in base.items():
        k,key=name.split("|")
        first=prior["class" if key=="profile" else "stored"]["rows"]["proxy_"+name]
        y=values[key]
        ok=np.isfinite(y).all(1)
        for j,tag in enumerate(g.SPECIES):
            obs=first["taxa"][tag]
            check(np.allclose([row[j],row[j+2],row[j+4]],[obs[q0]["beta"]
                  for q0 in ("indirect","modify","index")]),"proxy identity")
        z0=p.scaled(y[ok])
        jack[name]=f.fit(np.c_[v["c"][ok],z0[:,0]],p.io.dosage(x[ok,sources.index(k)]),
                     p.io.dosage(v["logs"][ok]),p.groups(v["family"][ok]),z0[:,1])
    rng=np.random.default_rng(SEED)
    home=med.si.resampler(h)
    away=med.si.resampler(p.groups(v["family"]))
    sims={k:[] for k in base}
    for i in range(DRAWS):
        j=home(rng)
        score=z.predict(donor[j],response[j],serum)
        b=estimates(v,score,values,away(rng),sources)
        for k,w in b.items():
            sims[k].append(w)
        if i%500==0:
            print("REFIT",i+1,flush=True)
    out={}
    for name,row in base.items():
        check(len(sims[name])>=.98*DRAWS,"calibration bootstrap")
        lo,hi=np.quantile(sims[name],[.025,.975],axis=0)
        x={k:dict(beta=float(b),ci=[float(l),float(h)]) for k,b,l,h in zip(REPORT,row,lo,hi)}
        out[name]=dict(summary=x,jackknife=jack[name],valid=len(sims[name]))
        for key in g.SPECIES:
            print("REFIT",name,key,len(sims[name]),g.show(jack[name][key]["p"]),
                  *[med.contrast(x[key+"."+k]) for k in ("interaction","ab","index")])
    g.write(__file__,dict(rows=out,seed=SEED,draws=DRAWS),["grain_calibrated"])


if __name__=="__main__":
    main()
