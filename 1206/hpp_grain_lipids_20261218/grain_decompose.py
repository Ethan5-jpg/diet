"""Which reported foods drive each calibrated serum interaction?

Use mutually exclusive blocks of survey terms. Compare scores to the actual
question, its amount interaction and inclusion of the remaining blocks.
A type multiplied by total intake is a survey regressor, not a type-specific
portion. Summing the block contributions recovers the joint coefficient.
"""
import gbase as g
import gassay as u
import gproxy as z
import gserum as a
import gdecompose as d
from gbase import p,check
import numpy as np

CASES=(("allgrain","cer_d18:1/c26:0","B","bread"),("allbread","pce_38:5","E","bread"),
       ("bread","pce_38:5","E","bread"),("cereal_other","pc_40:8","E","flakes"),
       ("granola","tag_43:1","E","granola"),("granola","tag_60:11","E","granola"),
       ("oats","profile","B","oatmeal"),("wholebread","tag_52:7","E","whole"),
       ("allbread","fa_18:1","E","bread"))


def alternatives(v,ok,y,terms,key,blocks):
    k="bread_type" if key=="whole" else key
    x=v["x"][key].to_numpy(float)[ok]
    amount=v["x"]["bread" if key in ("bread","whole") else "cereal"].to_numpy(float)[ok]
    part=terms[:,blocks[k]].sum(1)
    rest=terms[:,~blocks[k]].sum(1)
    args=(v["c"][ok],v["logs"][ok],v["family"][ok],y[ok])
    fitted={}
    for name,values,binary,ctl in (
          ("report",x,key in a.CHOICES,None),("weighted",x*amount,False,None),
          ("given_amount",x,key in a.CHOICES,amount),
          ("weighted_given_amount",x*amount,False,amount),
          ("specific",part,False,None),("remaining",rest,False,None),
          ("specific_joint",part,False,rest),("remaining_joint",rest,False,part)):
        if key=="bread" and name in ("weighted","given_amount","weighted_given_amount"):
            continue
        row=d.alternative(*args,values,binary,ctl)
        if row is not None:
            fitted[name]=row
    return fitted


def main():
    g.prepare()
    prior=g.result("grain_calibrated")["grid"]
    t,q,h,c,obs=z.donor()
    v=a.inputs()
    check(not set(t[g.FAM])&set(v["family"]),"calibration holdout")
    sources=sorted({s[0] for s in CASES})
    labels=list(p.ex.predictors(q))+[k+"_"+str(i) for k in a.QUANTITY for i in p.ex.CODES[k]]
    blocks=d.group_indices(labels)
    response=obs[sources].to_numpy(float)
    pieces=d.ridge(z.features(q),response,z.features(v["t"]))
    check(pieces.shape[1]==len(labels),"feature order")
    ys=u.readings(v["t"],sorted({s[1] for s in CASES}-{"profile"}))
    ys["profile"]=v["classes"]["profile"]
    out={}
    for key,lipid,marker,report in CASES:
        code=key+"|"+lipid
        y=ys[lipid]
        ok=np.isfinite(y).all(1)
        w=pieces[ok,:,sources.index(key)]
        m=p.io.dosage(v["logs"][ok])
        low,hi=p.scaled(y[ok]).T
        rows=d.decompose(np.c_[v["c"][ok],low],m,hi,w,g.SPECIES.index(marker),blocks)
        grid=prior["class" if lipid=="profile" else "stored"]
        beta=grid["rows"]["proxy_"+code]["taxa"][marker]["modify"]["beta"]
        check(np.isclose(sum(t["part"] for t in rows.values()),beta),"exact interaction")
        fitted=alternatives(v,ok,y,w,report,blocks)
        out[code]=dict(marker=marker,beta=beta,pieces=rows,models=fitted)
        print("PIECES",code,marker,g.show(beta),*[k+"="+str(round(t["share"],4))+"/"+str(round(t["part"],4))
              for k,t in rows.items() if max(abs(t["share"]),abs(t["part"]))>.02],flush=True)
    tests=[v[t] for case in out.values() for v in case["models"].values() for t in g.SPECIES]
    print("FAMILY",a.correct(tests,2*sum(5 if k[-1]=="bread" else 8 for k in CASES)))
    for name,w in out.items():
        for key,v0 in w["models"].items():
            b=v0[w["marker"]]
            if key in ("report","weighted_given_amount","specific_joint","remaining_joint") or b["holm"]<.05:
                print("PART",name,key,v0["n"],g.show(b["beta"],b["p"],b["holm"]))
    g.write(__file__,out,["grain_calibrated"])


if __name__=="__main__":
    main()
