"""Does the three-group indirect pattern survive blood-calendar adjustment?

Repeat the entire split-panel bootstrap with both blood dates, cyclic season
and measurement coverage in the serum equations. Preserve first-stage family
membership and all target-standardization rules. Transported products use
the unchanged external first equation. Future measurement conditions are
diagnostic controls, not proposed baseline covariates for causal inference.
"""
import gbase as g
import gproxy as z
import gassay as u
import gserum as a
import gmed as med
import grain_three_panel as tr
import grain_specificity as spec
from grain_transport import METRICS
from gbase import p,check
import numpy as np


def add_calendar(v,vals):
    cover=np.isfinite(np.stack(list(vals.values()),axis=2)).sum(2)
    c=np.c_[v["c"],spec.season(v["t"]),cover]
    check(np.isfinite(c).all(),"complete dates")
    return dict(v,c=c)


def main():
    g.prepare()
    old=g.result("grain_three_panel")
    g.result("grain_calendar")
    t,q,h,c,obs=z.donor()
    v=a.inputs()
    ab,idx=p.pa.sf.stool(t,v["taxa"])
    check(idx.equals(t.index) and not set(t[g.FAM])&set(v["family"]),"separate families")
    vals,_=u.stored(v,u.fields())
    measured=dict(vals,profile=v["classes"]["profile"])
    cols=sorted({k for k,_,_ in tr.CASES})
    train=tr.split(h)
    check(train.sum()==old["calibration"] and (~train).sum()==old["first"],"unchanged split")
    args=(measured,z.features(q),obs[cols].to_numpy(float),g.logeb(ab,v["taxa"]),c,h)
    baseline=tr.model(v,*args,train,0)
    target=add_calendar(v,vals)
    swapped=tr.model(target,*args,~train,0)
    point,draws=tr.model(target,*args,train,tr.DRAWS)
    rows={}
    for key,lipid,marker in tr.CASES:
        tag=key+"|"+lipid
        orig=old["rows"][tag]
        n=len(draws[tag])
        check(n>=.98*tr.DRAWS,"calendar bootstrap")
        lo,hi=np.quantile(draws[tag],[.025,.975],axis=0)
        out={}
        for j,k in enumerate((*g.SPECIES,"sum","difference")):
            ref=orig["results"][k]
            check(np.allclose(baseline[tag][:,j],[ref[name]["beta"] for name in METRICS]),
                  "unaltered reference")
            check(np.isclose(point[tag][0,j],ref["external"]["beta"]),"unchanged external slope")
            out[k]={name:dict(beta=float(point[tag][i,j]),ci=[float(lo[i,j]),float(hi[i,j])],
                            swapped=float(swapped[tag][i,j]),original=float(baseline[tag][i,j]))
                    for i,name in enumerate(METRICS)}
        for k in g.SPECIES:
            r=out[k]
            print("DATE",tag,k,orig["n"],n,*[med.contrast(r[i]) for i in ("ab","interaction","index")],
                  g.show(r["ab"]["swapped"],r["index"]["swapped"]))
        rows[tag]=dict(n=orig["n"],valid=n,rows=out)
    g.write(__file__,dict(draws=tr.DRAWS,rows=rows),["grain_three_panel","grain_calendar"])


if __name__=="__main__":
    main()
