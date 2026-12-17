"""Probe support and timing for selected raw lipid interactions.

Use restricted E. rectale ranges, deletion of any two households, leave-
household-out losses, and both stools together. A later stool is measured
after the follow-up blood and only serves as a timing diagnostic.
"""
import gbase as g
import grobust as u
import gfocal as f
import gserum as a
import gassay as r
from gbase import p,check
import numpy as np


CASES={"pc":("flakes","pc_40:8"),"pce":("bread","pce_38:5"),
       "coq":("flakes","coenzyme_q10"),"fa":("bread","fa_18:1")}


def main():
    g.prepare()
    g.result("grain_flakes")
    old=g.result("grain_raw_influence")["results"]["component"]
    v=a.inputs()
    other=f.late(v)
    raw=r.readings(v["t"],[k for _,k in CASES.values()])
    result={}
    for tag,(key,k) in CASES.items():
        y=raw[k]
        c,x,m,h,ys=a.model_input(v,key,y)
        ok=np.isfinite(y).all(1)&v["x"][key].notna().to_numpy()
        x0=v["x"][key].to_numpy(float)[ok]
        m0=v["logs"][ok]
        binary=key in a.CHOICES
        z=np.c_[c,ys[:,0]]
        loss=u.held(np.c_[c,y[ok,0]],x0,m0,h,y[ok,1],binary)
        pair=u.leave_pairs(z,x,m,h,ys[:,1])
        support=u.support(z,x,m,h,ys[:,1],binary)
        e=old[key+"|"+k+"|E"]
        check(np.isclose(support["all"]["beta"]["beta"],e["beta"]),"same candidate")
        m1=other[ok]
        good=np.isfinite(m1).all(1)
        time=u.joint_times(z[good],x[good],p.io.dosage(m0[good]),p.io.dosage(m1[good]),
                           p.groups(h[good]),ys[good,1])
        print("LOSS",tag,*[g.show(w["gain"],w["mae_gain"],w["improved"],w["nf"]) for w in loss.values()])
        print("DELETE",tag,pair["n"],g.show(*pair["low"],*pair["high"]))
        for name,t in time.items():
            print("TIME",tag,name,good.sum(),g.show(t["rho"],*[t[k][b] for k in ("early","late","change","stable")
                                          for b in ("beta","p")]))
        for name,t in support.items():
            w=t["beta"]
            print("KEEP",tag,name,t["n"],t.get("positive","-"),g.show(w["beta"],*w["ci"],w["p"],
                  *[t[k][b] for k in ("no","yes") if k in t for b in ("beta","p")]))
        result[tag]=dict(pair=pair,loss=loss,support=support,timing=time,paired=int(good.sum()))
    g.write(__file__,result,["grain_flakes","grain_raw_influence"])


if __name__=="__main__":
    main()
