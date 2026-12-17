"""How specific are the selected paths and interactions to the nominated taxa?

For each endpoint replace just one taxon, holding the other fixed in the
same observations. Require detection in >=10 people on each side of the
diet split. Rank household jackknife statistics, also matching 12 organisms
on stool prevalence, log mean and log SD without reference to lipid levels.
Ranks are descriptive and not corrected significance levels.
"""
import gbase as g
import gserum as a
import gassay as u
import gresample as r
import gproxy as z
import grain_calibrated as cal
import grain_specificity as spec
from gbase import p,check
import numpy as np

CASES=(("bread","pce_38:5","E"),("flakes","pc_40:8","E"),("proxy_allgrain","cer_d18:1/c26:0","B"),
       ("proxy_granola","tag_43:1","E"),("whole","tag_52:7","E"),("bread","fa_22:0_behenic_acid","E"),
       ("oatmeal","tag_54:1","B"),("bread","pe","E"))
NEAR=12


def candidates(ab,x,ids,j):
    high=x>np.median(x) if len(np.unique(x))>2 else x>0
    mask=((ab[high]>0).sum(0)>=10)&((ab[~high]>0).sum(0)>=10)
    mask[ids[1-j]]=False
    ok=np.flatnonzero(mask)
    check(ids[j] in ok and len(ok)>NEAR,"comparison pool")
    raw=np.log1p(ab[:,ok]/.0001)
    center=np.flatnonzero(ok==ids[j])[0]
    stats=np.c_[(raw>0).mean(0),raw.mean(0),raw.std(0)]
    d=(((stats-stats[center])/np.maximum(stats.std(0),1.e-10))**2).sum(1)
    d[center]=np.inf
    return p.io.dosage(raw),center,np.argsort(d,kind="stable")[:NEAR]


def stats(c,x,m,other,h,y):
    cov=np.c_[c,x,other,y[:,0]]
    def fit(q,t,w):
        b,d,_=r.delete(q,t[:,None],w,h)
        return b[0],b[0]/np.linalg.norm(d)
    a0,t0=fit(c,x,m)
    b,t1=fit(cov,m,y[:,1])
    d,t2=fit(np.c_[cov,m,x*other],x*m,y[:,1])
    return [(a0,t0),(b,t1),(d,t2),(a0*b,min(abs(t0),abs(t1))),(a0*d,min(abs(t0),abs(t2)))]


def rank(c,x,markers,ab,ids,j,h,y):
    matrix,center,near=candidates(ab,x,ids,j)
    check(np.allclose(matrix[:,center],markers[:,j]),"gut alignment")
    values=np.array([stats(c,x,m,markers[:,1-j],h,y) for m in matrix.T])
    check(np.isfinite(values).all(),"score coverage")
    out={}
    for i,label in enumerate(("a","b","interaction","ordinary","index")):
        t=np.abs(values[:,i,1])
        top=t>t[center]+1.e-8
        out[label]=dict(value=float(values[center,i,0]),stat=float(values[center,i,1]),
              rank=1+int(top.sum()),near_stronger=int(top[near].sum()),n=len(t))
    return out


def main():
    g.prepare()
    g.result("grain_precision")
    g.result("grain_specificity")
    info=g.result("grain_validate")["info"]
    v=a.inputs()
    t,q,h,_,obs=z.donor()
    check(not set(t[g.FAM])&set(v["family"]),"separate families")
    v["x"]=v["x"].join(cal.learn(q,h,obs,v["t"],info))
    values=u.stored(v,u.fields())[0]
    cover=np.isfinite(np.stack(list(values.values()),axis=2)).sum(2)
    dates=spec.season(v["t"])
    ids=p.panel_indices(v["taxa"])[1:][::-1]
    out={}
    for key,label,marker in CASES:
        ys=values if key.startswith("proxy_") or key=="flakes" else (
           v["classes"] if label=="pe" else v["molecules"])
        y=ys[label]
        ok=v["x"][key].notna().to_numpy()&np.isfinite(y).all(1)
        c,x,m,gid,response=a.model_input(v,key,y)
        i=g.SPECIES.index(marker)
        ab=v["ab"][ok]
        high=x>np.median(x) if len(np.unique(x))>2 else x>0
        tag=key+"|"+label+"|"+marker
        if min((ab[take,ids[i]]>0).sum() for take in (high,~high))<10:
            print("UNSUPPORTED",tag)
            continue
        target={}
        for mode,ctl in [("base",c),("dates_coverage",np.c_[c,dates[ok],cover[ok]])]:
            results=rank(ctl,x,m,ab,ids,i,gid,response)
            ref=a.estimate(ctl,x,m,gid,response)["taxa"][marker]
            check(all(np.isclose(results[k]["value"],ref[l]["beta"])
                  for k,l in [("a","a"),("b","b"),("interaction","modify"),
                              ("ordinary","indirect"),("index","index")]),"matched estimates")
            print("RANK",tag,mode,len(x),results["a"]["n"],
                  *[str(q["rank"])+"/"+str(q["near_stronger"]) for q in results.values()],
                  g.show(results["interaction"]["value"],results["interaction"]["stat"]),flush=True)
            target[mode]=results
        out[tag]=dict(n=len(x),rows=target)
    g.write(__file__,dict(near=NEAR,rows=out),["grain_precision","grain_specificity","grain_validate"])


if __name__=="__main__":
    main()
