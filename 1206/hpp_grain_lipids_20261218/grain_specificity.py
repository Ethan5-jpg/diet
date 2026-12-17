"""Specificity of selected interactions relative to matched serum measurements.

Only real pairs contribute to each reference. Subtract independently scaled
features, not log mass ratios. Conditioning on same-wave coverage or the
rest of the lipidome is a diagnostic and not a primary causal adjustment.
"""
import gbase as g
import gfocal as f
import gproxy as z
import gserum as a
import gassay as u
import grain_calibrated as cal
from gbase import p,check
import numpy as np
import pandas as pd

CASES=(("proxy_allgrain","cer_d18:1/c26:0","B"),("bread","cer_d18:1/c26:0","B"),
       ("bread","pce_38:5","E"),("flakes","pc_40:8","E"),("flakes","coenzyme_q10","E"),
       ("bread","fa_18:1","E"),("proxy_granola","tag_43:1","E"),
       ("proxy_granola","tag_60:11","E"))


def standard(vals):
    out={}
    for key,w in vals.items():
        ok=np.isfinite(w).all(1)
        r=np.full(w.shape,np.nan)
        r[ok]=p.scaled(w[ok])
        out[key]=r
    return out


def reference(data,key,same):
    code=key.split("_")[0]
    others=[w for k,w in data.items() if k!=key and ((k.split("_")[0]==code)==same)]
    if len(others)<2:
        return 0,None
    panel=np.stack(others)
    count=np.isfinite(panel[:,:,0]).sum(0)
    q=np.nansum(panel,axis=0)/np.maximum(1,count[:,None])
    q[count<max(2,.5*len(others))]=np.nan
    return len(others),q


def season(t):
    v=[]
    for dt in (t.y0,t.y1):
        u=(dt-pd.Timestamp("2019-01-01")).dt.days/365.25
        v.extend([u,np.cos(2*np.pi*u),np.sin(2*np.pi*u)])
    return np.column_stack(v)


def diagnostics(v,vals,std,key,lipid):
    y=std[lipid]
    rep=v["x"][key].to_numpy(float)
    ok=np.isfinite(rep)&np.isfinite(y).all(1)
    pair=np.stack(list(vals.values()),axis=2)
    cols=np.isfinite(pair).sum(2)
    # Exclude the target itself. With observed pairs it contributes one
    # identically to both counts.
    coverage=cols-1.
    t=v["t"]
    out={}
    def estimate(name,who,yy,controls,change=False):
        if not a.eligible(rep[who],key in a.CHOICES) or not np.isfinite(yy[who]).all():
            return
        x=a.exposure(rep[who],key in a.CHOICES)
        m=p.io.dosage(v["logs"][who])
        h=p.groups(v["family"][who])
        c=controls[who]
        low,high=yy[who].T
        z0=np.c_[c,low] if not change else c
        out[name]=f.fit(z0,x,m,h,high-low if change else high)
    c=v["c"]
    calendar=season(t)
    estimate("target",ok,y,c)
    estimate("calendar",ok,y,np.c_[c,calendar])
    estimate("observed",ok,y,np.c_[c,coverage])
    estimate("both",ok,y,np.c_[c,coverage,calendar])
    record={}
    for label,same in [("class",True),("rest",False)]:
        n,ref=reference(std,lipid,same)
        record[label]=n
        if ref is None:
            continue
        sel=ok&np.isfinite(ref).all(1)
        estimate(label+"_match",sel,y,c)
        estimate(label+"_alone",sel,ref,c)
        estimate(label+"_relative",sel,y-ref,c)
        estimate(label+"_delta",sel,y-ref,c,True)
        estimate(label+"_adjust",sel,y,np.c_[c,ref])
    return dict(rows=out,peers=record)


def main():
    g.prepare()
    known=g.result("grain_validate")
    g.result("grain_ceramide")
    g.result("grain_flakes")
    v=a.inputs()
    t,q,h,c,obs=z.donor()
    check(not set(t[g.FAM])&set(v["family"]),"unrelated diets")
    v["x"]=v["x"].join(cal.learn(q,h,obs,v["t"],known["info"]))
    vals,meta=u.stored(v,u.fields())
    std=standard(vals)
    output={k+"|"+j:diagnostics(v,vals,std,k,j) for k,j,_ in CASES}
    diff=[r[j] for w in output.values() for tag,r in w["rows"].items()
          if tag.endswith("_relative") for j in g.SPECIES]
    print("TEST",a.correct(diff,4*len(CASES)))
    for k,j,code in CASES:
        key=k+"|"+j
        r=output[key]
        print("ANCHOR",key,code,r["peers"],g.show(*[r["rows"][lab][code][name]
                    for lab in ("target","calendar","observed","both") for name in ("beta","p")]))
        for suffix in ("class","rest"):
            if suffix+"_relative" not in r["rows"]:
                continue
            part=r["rows"][suffix+"_relative"]
            print("REFERENCE",key,suffix,part["n"],g.show(*[r["rows"][suffix+"_"+lab][code][name]
                  for lab in ("match","alone","relative","delta","adjust") for name in ("beta","p")],
                  part[code]["holm"]))
    g.write(__file__,output,["grain_validate","grain_ceramide","grain_flakes"])


if __name__=="__main__":
    main()
