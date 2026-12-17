"""Same-person prospective serum checks using diary-calibrated survey scores.

Choose a reliability screen before testing these scores: at least 10 percent
lower mean squared error than the training mean in family cross-validation.
No later diary, stool or lipid is used to construct a score. The original
questions remain separate because a proxy is a mixture of survey signals.
No formal independent replication of outcomes is implied.
"""
import gbase as g
import gproxy as z
import gserum as a
import gassay as u
from gbase import p,check
import pandas as pd
import numpy as np


def learn(q,h,obs,dest,prior):
    cols=list(z.SOURCES)
    y=obs[cols].to_numpy(float)
    pred,ref=z.cross(q,h,y)
    gain=1-np.mean((pred-y)**2,axis=0)/np.mean((ref-y)**2,axis=0)
    check(np.allclose(gain,[prior[k]["gain"] for k in cols]),"locked calibration")
    keys=[k for k,w in zip(cols,gain) if w>=.10]
    x=z.predict(z.features(q),obs[keys].to_numpy(float),z.features(dest))
    return pd.DataFrame(x,index=dest.index,columns=["proxy_"+k for k in keys])


def main():
    g.prepare()
    prior=g.result("grain_validate")
    old=g.result("grain_assay")
    t,q,h,c,obs=z.donor()
    v=a.inputs()
    check(len(t)==prior["n"] and not set(t[g.FAM])&set(v["family"]),"holdout survey")
    v["x"]=learn(q,h,obs,v["t"],prior["info"])
    first={}
    for key in v["x"]:
        c,x,m,h,_=a.model_input(v,key)
        first[key]=a.marginal(c,x,m,h)
    a.correct([r for w in first.values() for r in w.values()])
    for key,w in first.items():
        print("FIRST",key,g.show(*[z[k] for z in w.values() for k in ("beta","p","q")]))
    values,cover=u.stored(v,u.fields())
    check(cover==old["strict"]["coverage"],"native coverage")
    rows={}
    for label,traits in [("class",v["classes"]),("stored",values)]:
        print("GRID",label,len(traits),len(v["x"]),flush=True)
        rows[label]=a.screen(v,traits)
    for src,target in (("stored","pce_38:5"),("stored","pc_40:8"),("stored","tag_52:7"),
                       ("stored","fa_22:0_behenic_acid"),("stored","tag_54:1"),("class","pe")):
        for k in ("proxy_allbread","proxy_bread","proxy_wholebread","proxy_grain_minus_veg",
                  "proxy_nonpotato_minus_veg","proxy_cereal_other","proxy_oats"):
            label=k+"|"+target
            w=rows[src]["rows"].get(label)
            if w is not None:
                print("CHECK",label,*[g.show(t["indirect"]["beta"],t["indirect"]["p"],
                       t["modify"]["beta"],t["modify"]["p"],t["modify"]["q"]) for t in w["taxa"].values()])
    g.write(__file__,dict(first=first,grid=rows),["grain_validate","grain_assay"])


if __name__=="__main__":
    main()
