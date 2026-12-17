"""Can actual follow-up diaries recapture selected survey interactions?

These diaries generally follow serum. This is a timing/construct check only.
No retrospective observation is substituted for a prospective exposure.
Retain eligible and ineligible branches to document sparse overlap.
"""
import gbase as g
import gassay as u
import gfocal as f
import gproxy as z
import gserum as a
import gresample as r
import numpy as np
from gbase import p,check

MATCH={"bread":("allbread","bread","wholebread","grain_minus_veg","nonpotato_minus_veg"),
       "flakes":("cereal","cereal_other","breakfast","corn_flakes","fiber_label"),
       "whole":("wholebread","whole_or_rye","whole_minus_bread"),
       "oatmeal":("oats","oats_granola")}

PAIRS=(("bread","pce_38:5"),("flakes","pc_40:8"),("flakes","coenzyme_q10"),
       ("whole","tag_52:7"),("oatmeal","tag_54:1"),("bread","fa_22:0_behenic_acid"))


def estimates(c,h,x,m,y,key,d1):
    q=a.exposure(x,key in a.CHOICES)
    z=p.io.dosage(d1)
    w=p.io.dosage(m)
    prior,follow=p.scaled(y).T
    t=np.c_[c,prior,w]
    out={}
    for tag,terms in (("report",[q]),("diary",[z]),("together",[q,z])):
        a0=np.column_stack(terms)
        use=np.column_stack([w*d[:,None] for d in terms])
        d=np.c_[t,a0]
        if np.linalg.matrix_rank(np.c_[d,use])<np.linalg.matrix_rank(d)+use.shape[1]:
            continue
        b,u,_=r.delete(d,use,follow,h)
        out[tag]={name:p.st.interval(b[i],u[:,i]) for i,name in enumerate(
                  (("report_" if j==0 and tag!="diary" else "diary_")+s
                   for j in range(len(terms)) for s in g.SPECIES))}
    return out


def main():
    g.prepare()
    known=g.result("grain_validate")
    g.result("grain_flakes")
    v=a.inputs()
    t,obs,info=z.cohort_late(v)
    check(info==known["timing"],"late diary alignment")
    idx=v["t"].index.get_indexer(t.index)
    h=t[g.FAM].to_numpy()
    measures=u.readings(t,[k for _,k in PAIRS])
    base=v["c"][idx]
    survey=v["x"].loc[t.index]
    post=f.late(v)[idx]
    days=g.rec.summaries(t,g.rec.da.daily(t))
    measured=days.end.lt(t.gut2_date).to_numpy()
    post[~measured]=np.nan
    data={}
    tests=[]
    for key,k in PAIRS:
        y=measures[k]
        x=survey[key].to_numpy(float)
        for when,markers in (("before",v["logs"][idx]),("after",post)):
            ok=np.isfinite(y).all(1)&np.isfinite(x)&np.isfinite(markers).all(1)
            for name in MATCH[key]:
                code="|".join((when,k,name))
                u0=obs[name].to_numpy(float)[ok]
                row=dict(available=g.count(ok),nonzero=g.count(u0!=0))
                data[code]=row
                if not a.eligible(x[ok],key in a.CHOICES) or np.count_nonzero(u0)<10:
                    continue
                row["fits"]=estimates(base[ok],p.groups(h[ok]),x[ok],markers[ok],y[ok],key,u0)
                for label,s in row["fits"].items():
                    if label=="diary":
                        tests.extend(s.values())
    if tests:
        print("ACTUAL",info,a.correct(tests,2*len(data)))
    for code,w in data.items():
        if "fits" not in w:
            if code.startswith("before"):
                print("LOW",code,w["available"],w["nonzero"])
            continue
        t0=w["fits"]
        print("ACT",code,w["available"],w["nonzero"],g.show(*[t0[m][m+"_"+j][field]
              for m in ("report","diary") for j in g.SPECIES for field in ("beta","p")]))
    g.write(__file__,dict(results=data,info=info),["grain_validate","grain_flakes"])


if __name__=="__main__":
    main()
