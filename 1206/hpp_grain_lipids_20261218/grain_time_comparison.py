"""Compare early versus post-outcome stool moderation in identical families.

Keep exposure fixed and use pairs with both stool visits in the proper
order. Test the paired difference of the two separate regressions with a
synchronized household jackknife. In a second model include both stools
and both sets of product terms. These are timing diagnostics, not a causal
negative control: late gut samples can reflect prior diet or health changes.
"""
import gbase as g
import gproxy as z
import gassay as u
import gserum as a
import gfocal as f
import gresample as r
import grobust as rob
import grain_breakfast as br
import grain_taxon_rank as taxa
import grain_calibrated as cal
from gbase import p,check
import numpy as np

CASES=((br.MAIN,br.LIPID),("cereal",br.LIPID),("bread","pce_38:5"),
       ("flakes","pc_40:8"),("proxy_granola","tag_43:1"),("proxy_allgrain","cer_d18:1/c26:0"))


def fit(c,x,m0,m1,h,y):
    def one(m):
        return r.delete(np.c_[c,x,m],x[:,None]*m,y,h)
    b,d,_=one(m0)
    a0,e,_=one(m1)
    joint=rob.joint_times(c,x,m0,m1,h,y)
    out={}
    for j,name in enumerate(g.SPECIES):
        info=joint[name]
        q=info["change"]
        test=dict(beta=-q["beta"],p=q["p"],se=q["se"],ci=[-q["ci"][1],-q["ci"][0]])
        out[name]=dict(early=p.st.interval(b[j],d[:,j]),late=p.st.interval(a0[j],e[:,j]),
            diff=p.st.interval(b[j]-a0[j],d[:,j]-e[:,j]),given_early=info["early"],
            given_late=info["late"],joint_diff=test,r=info["rho"])
    return out


def main():
    g.prepare()
    ref=g.result("grain_breakfast")
    g.result("grain_taxon_rank")
    info=g.result("grain_validate")["info"]
    v=a.inputs()
    t,q,h,_,obs=z.donor()
    check(not set(t[g.FAM])&set(v["family"]),"disjoint calibration")
    v["x"]=v["x"].join(cal.learn(q,h,obs,v["t"],info))
    vals,_=u.stored(v,u.fields())
    late=f.late(v)
    delta=(v["t"].gut2_date-v["t"].y1).dt.days.to_numpy(float)
    out={}
    ranks={}
    for k,lipid in CASES:
        y=vals[lipid]
        xraw=v["x"][k].to_numpy(float)
        ok=np.isfinite(xraw)&np.isfinite(late).all(1)&np.isfinite(y).all(1)
        check((delta[ok]>0).all() and a.eligible(xraw[ok],k in a.CHOICES),"post-blood support")
        c=br.controls(v,vals,lipid)
        x=a.exposure(xraw[ok],k in a.CHOICES)
        m0=v["logs"][ok]
        m1=late[ok]
        fam=p.groups(v["family"][ok])
        low,high=p.scaled(y[ok]).T
        for tag in ("base","both"):
            name=k+"|"+lipid+"|"+tag
            ctl=np.c_[c[tag][ok],low]
            if k==br.MAIN:
                ids=p.panel_indices(v["taxa"])[1:][::-1]
                args=a.model_input(dict(v,c=c[tag]),k,y)
                ranks[tag]=taxa.rank(*args[:3],v["ab"],ids,0,*args[3:])
                check(np.isclose(ranks[tag]["interaction"]["value"],ref["tests"][k][tag]["E"]["beta"]),
                      "same full slope")
            for units in ("visit","common"):
                if units=="common":
                    a0,a1=np.split(p.io.dosage(np.vstack([m0,m1])),2)
                else:
                    a0,a1=p.io.dosage(m0),p.io.dosage(m1)
                row=fit(ctl,x,a0,a1,fam,high)
                out[name+"|"+units]=dict(n=len(x),nf=int(fam.max()+1),
                        gap=np.quantile(delta[ok],[.25,.5,.75]).tolist(),taxa=row)
    for metric in ("diff","joint_diff"):
        tests=[w[metric] for u0 in out.values() for w in u0["taxa"].values()]
        print("TIME",metric,a.correct(tests,len(CASES)*2*2*2))
    for name,w in out.items():
        j="B" if "cer_d18" in name else "E"
        u0=w["taxa"][j]
        if name.endswith("visit") or name.startswith(br.MAIN):
            print("GAP",name,j,w["n"],w["gap"][1],g.show(u0["r"]),
                *[g.show(u0[k]["beta"],u0[k]["p"]) for k in ("early","late","given_early","given_late")],
                *[g.show(u0[k]["beta"],*u0[k]["ci"],u0[k]["p"],u0[k]["holm"]) for k in ("diff","joint_diff")])
    for k,x in ranks.items():
        print("RANK",k,x["interaction"])
    g.write(__file__,dict(rows=out,ranks=ranks),["grain_breakfast","grain_taxon_rank","grain_validate"])


if __name__=="__main__":
    main()
