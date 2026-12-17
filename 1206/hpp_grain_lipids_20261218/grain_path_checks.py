"""Probe the specificity of the three leading ordinary products.

Keep both bacteria in the outcome model. Compare whole versus white
at a fixed sum of these indicators and then within exclusive reporters.
In the fixed-sum design the whole indicator coefficient is the difference
between the two separate type coefficients. The change product uses
wave-standardized lipids. Only ordinary products are interpreted here.
"""
import gbase as g
import gbridge as d
import gfocal as f
import gmed as med
import gserum as a
import grain_specificity as spec
from gbase import p,check
import numpy as np

SEED=310827
DRAWS=2999
CASES=("whole","behenic","oat")


def choices(frame,key):
    names=[s for s in d.design(key) if s!=key]
    out={"quantity_types":frame[names].to_numpy(float)}
    if key=="whole":
        z=frame[names].copy()
        z["white"]=z.white+frame.whole
        out["whole_minus_white"]=z.to_numpy(float)
        x=z.drop(columns="white").to_numpy(float)
        # One of white and whole, neither brown nor other.
        alone=z.white.eq(1)&z.brown.eq(0)&z.other.eq(0)
        x[~alone.to_numpy()]=np.nan
        out["exclusive"]=x
    return out


def designs(v,key):
    t=v["t"]
    c=v["c"]
    extra=f.extra(t)
    if key in a.QUANTITY:
        extra=np.delete(extra,list(p.co.FOODS).index(key),axis=1)
    ri=p.panel_indices(v["taxa"])[0]
    third=np.log1p(v["ab"][:,ri]/.0001)
    controls=choices(v["x"],key)
    dt=spec.season(t)
    habits=np.c_[extra,third]
    out={"base":c,"basic":v["basic"],"dates":np.c_[c,dt],
         "other_diet":np.c_[c,extra],"bromii":np.c_[c,third],
         "dates_diet_bromii":np.c_[c,dt,habits]}
    out.update({label:np.c_[c,z] for label,z in controls.items()})
    return out


def main():
    g.prepare()
    old=g.result("grain_missing")
    g.result("grain_bread_contrast")
    v=a.inputs()
    rows={}
    for j,tag in enumerate(CASES):
        key,lipid=med.TARGETS[tag]
        marker="B" if tag=="oat" else "E"
        x=v["x"][key].to_numpy(float)
        y=v["molecules"][lipid]
        out={}
        for name,c in designs(v,key).items():
            ok=np.isfinite(x)&np.isfinite(y).all(1)&np.isfinite(c).all(1)
            if not a.eligible(x[ok],key in a.CHOICES):
                continue
            result=med.bootstrap(c[ok],x[ok],v["logs"][ok],y[ok],p.groups(v["family"][ok]),SEED+j,DRAWS)
            w=result["results"]
            if name=="base":
                orig=old["results"][tag]["complete"]["results"]
                check(all(np.isclose(w[k]["beta"],orig[k]["beta"]) for k in w),"primary fit")
            out[name]=result
            print("PATH",tag,name,marker,result["n"],result["valid"],
                  *[med.contrast(w[marker+"."+i]) for i in ("a","b","ab","delta")],
                  med.contrast(w["difference.ab"]),flush=True)
        rows[tag]=out
    g.write(__file__,dict(seed=SEED,draws=DRAWS,rows=rows),["grain_missing","grain_bread_contrast"])


if __name__=="__main__":
    main()
