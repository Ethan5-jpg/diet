"""Three non-overlapping groups for diary calibration and two path regressions.

In one half of donor families learn a survey-to-diary map. In the other
half use this prediction to estimate the diet to stool equation. Use only
the paired serum families for the outcome equation. Re-estimate all three
steps in each bootstrap. Swap the two donor halves for a point diagnostic.
The serum cohort is reused after selection. The transported estimate is
conditional on comparable slopes and the map measures a predicted diet.
"""
import gbase as g
import gproxy as z
import gassay as u
import gserum as a
import gmed as med
import grain_transport as tr
from gbase import p,check
import numpy as np

CASES=(("allgrain","cer_d18:1/c26:0","B"),("allbread","pce_38:5","E"),
       ("cereal_other","pc_40:8","E"),("granola","tag_43:1","E"),
       ("wholebread","tag_52:7","E"),("oats","tag_54:1","B"),
       ("allbread","fa_22:0_behenic_acid","E"),("oats","profile","B"))
SEED=919338
DRAWS=2999


def split(gid):
    labels=np.unique(gid)
    train=np.isin(gid,np.random.default_rng(SEED).permutation(labels)[:len(labels)//2])
    check(not set(gid[train])&set(gid[~train]),"family partition")
    return train


def model(v,ys,src,food,m0,c,gid,train,draws):
    target=z.features(v["t"])
    hold=~train
    cols=sorted({k for k,_,_ in CASES})
    to=np.vstack([src[hold],target])
    nt=len(target)
    nh=hold.sum()
    sx,sy=src[train],food[train]
    def step(i,j,k):
        pred=z.predict(sx[i],sy[i],to)
        raw={}
        for key,label,_ in CASES:
            y=ys[label]
            x=pred[:,cols.index(key)]
            left=(np.c_[x[:nh],m0[hold]],np.ones(nh,bool),c[hold],None)
            right=(np.c_[x[nh:],v["logs"]],np.isfinite(y).all(1),v["c"],y)
            result=tr.refit(right,left,k,j,False)
            if result is not None:
                raw[key+"|"+label]=result
        return raw
    base=step(np.arange(len(sx)),np.arange(nh),np.arange(nt))
    check(len(base)==len(CASES),"candidate panel")
    if not draws:
        return base
    rng=np.random.default_rng(SEED+1)
    resample=[med.si.resampler(p.groups(q)) for q in [gid[train],gid[hold],v["family"]]]
    sims={k:[] for k in base}
    for j in range(draws):
        w=step(*[s(rng) for s in resample])
        for name,d in w.items():
            sims[name].append(d)
        if j%500==0:
            print("TRIPLE",j+1,flush=True)
    return base,sims


def main():
    g.prepare()
    old=g.result("grain_validate")
    g.result("grain_recalibrate")
    g.result("grain_transport")
    g.result("grain_ceramide")
    t,q,gid,c,obs=z.donor()
    v=a.inputs()
    check(len(t)==old["n"] and not set(t[g.FAM])&set(v["family"]),"held-out families")
    ab,idx=p.pa.sf.stool(t,v["taxa"])
    check(idx.equals(t.index),"stool order")
    measured=u.readings(v["t"],sorted({s[1] for s in CASES}-{"profile"}))
    measured["profile"]=v["classes"]["profile"]
    cols=sorted({k for k,_,_ in CASES})
    train=split(gid)
    args=(v,measured,z.features(q),obs[cols].to_numpy(float),g.logeb(ab,v["taxa"]),c,gid)
    print("SPLIT",train.sum(),(~train).sum(),len(v["t"]),flush=True)
    reverse=model(*args,~train,0)
    base,sims=model(*args,train,DRAWS)
    rows={}
    for key,lipid,marker in CASES:
        tag=key+"|"+lipid
        n=len(sims[tag])
        check(n>=.98*DRAWS,"resample support")
        lo,hi=np.quantile(sims[tag],[.025,.975],axis=0)
        out={}
        for j,k in enumerate((*g.SPECIES,"sum","difference")):
            out[k]={metric:dict(beta=float(base[tag][i,j]),ci=[float(lo[i,j]),float(hi[i,j])],
                       reverse=float(reverse[tag][i,j])) for i,metric in enumerate(tr.METRICS)}
        rows[tag]=dict(valid=n,n=int(np.isfinite(measured[lipid]).all(1).sum()),results=out)
        for name in g.SPECIES:
            m=out[name]
            print("THREE",tag,name,rows[tag]["n"],n,*[med.contrast(m[k]) for k in
                  ("external","ab","interaction","index","internal_index")],g.show(m["index"]["reverse"]))
    g.write(__file__,dict(calibration=int(train.sum()),first=int((~train).sum()),seed=SEED,
            draws=DRAWS,rows=rows),["grain_validate","grain_recalibrate","grain_transport","grain_ceramide"])


if __name__=="__main__":
    main()
