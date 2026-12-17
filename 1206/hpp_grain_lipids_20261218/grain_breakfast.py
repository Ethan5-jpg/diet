"""Diagnose breakfast cereal scores after the date/coverage screen.

PC 34:4 was identified after adding post-baseline coverage. Evaluate the
baseline model, robustness to other coverage definitions, the exact score
decomposition and direct survey alternatives. Interval estimates are
post-selection and conditional on the predictions.
"""
import gbase as g
import gassay as u
import gserum as a
import gproxy as z
import gdecompose as d
import gfocal as f
import grobust as r
import grain_calibrated as cal
import grain_ceramide as cer
import grain_specificity as spec
from gbase import p,check
import numpy as np

LIPID="pc_34:4"
MAIN="proxy_breakfast"
ACTUAL=("cereal","flakes","oatmeal","granola","bread")
OTHER=("proxy_cereal","proxy_granola","proxy_cereal_other","proxy_oats","proxy_oats_granola")


def controls(v,vals,label):
    dates=spec.season(v["t"])
    counts=lambda pred:np.isfinite(np.stack([x for k,x in vals.items()
                                if k!=label and pred(k)],2)).sum(2)
    cover=counts(lambda k:True)
    non=counts(lambda k:k.split("_")[0]!=label.split("_")[0])
    c=v["c"]
    return dict(base=c,dates=np.c_[c,dates],coverage=np.c_[c,cover],both=np.c_[c,dates,cover],
                first_only=np.c_[c,dates,cover[:,0]],late_only=np.c_[c,dates,cover[:,1]],
                other_classes=np.c_[c,dates,non],basic_full=np.c_[v["basic"],dates,cover])


def estimate(v,ys,controls):
    out={}
    for key in (MAIN,*OTHER,*ACTUAL):
        out[key]={}
        for tag,ctl in controls.items():
            if key!=MAIN and tag not in ("base","both"):
                continue
            params=a.model_input(dict(v,c=ctl),key,ys)
            if params is None:
                continue
            c,x,m,h,y=params
            out[key][tag]=f.fit(np.c_[c,y[:,0]],x,m,h,y[:,1])
    a.correct([obj[k] for u0 in out.values() for obj in u0.values() for k in g.SPECIES])
    return out


def attribution(v,y,q,truth,ctl):
    labels=list(p.ex.predictors(q))+[k+"_"+str(i) for k in a.QUANTITY for i in p.ex.CODES[k]]
    blocks=d.group_indices(labels)
    term=d.ridge(z.features(q),truth[["breakfast"]].to_numpy(float),z.features(v["t"]))[:,:,0]
    m=p.io.dosage(v["logs"])
    low,high=p.scaled(y).T
    out={}
    for name in ("base","both"):
        c=ctl[name]
        items=d.decompose(np.c_[c,low],m,high,term,0,blocks)
        comp={}
        for k in ("cereal","granola","flakes","oatmeal"):
            x=term[:,blocks[k]].sum(1)
            rest=term[:,~blocks[k]].sum(1)
            for tag,data,adjust in (("only",x,None),("others",rest,None),("joint",x,rest)):
                if data.std()<1.e-8:
                    continue
                w=d.alternative(c,v["logs"],v["family"],y,data,False,adjust)
                if w is not None:
                    comp[k+"."+tag]=w
        out[name]=dict(items=items,compare=comp)
    return out


def main():
    g.prepare()
    old=g.result("grain_date_screen")["rows"]
    ref=g.result("grain_calibrated")["grid"]["stored"]["rows"]
    info=g.result("grain_validate")["info"]
    v=a.inputs()
    t,q,gid,c,obs=z.donor()
    check(not set(t[g.FAM])&set(v["family"]),"distinct families")
    v["x"]=v["x"].join(cal.learn(q,gid,obs,v["t"],info))
    values,_=u.stored(v,u.fields())
    y=values[LIPID]
    check(np.isfinite(y).all(),"complete pairs")
    check(old["both"][MAIN+"|"+LIPID+"|E"]["union"]<.05,"follow-up target")
    ctl=controls(v,values,LIPID)
    tests=estimate(v,y,ctl)
    pieces=attribution(v,y,q,obs,ctl)
    matches=spec.diagnostics(v,values,spec.standard(values),MAIN,LIPID)
    check(np.isclose(tests[MAIN]["base"]["E"]["beta"],ref[MAIN+"|"+LIPID]["taxa"]["E"]["modify"]["beta"]),
          "original slope")
    for key,rows in tests.items():
        for label,row in rows.items():
            w=row["E"]
            print("MODEL",key,label,row["n"],g.show(w["beta"],*w["ci"],w["p"],w["holm"],
                  row["B"]["beta"],row["B"]["p"],row["difference"]["p"]),flush=True)
    post=f.late(v)
    diag={}
    for label,block in pieces.items():
        beta=tests[MAIN][label]["E"]["beta"]
        check(np.isclose(sum(w["part"] for w in block["items"].values()),beta),"sum of contributions")
        for k,w in block["items"].items():
            print("PIECE",label,k,g.show(w["share"],w["part"]))
        data=dict(v,c=ctl[label])
        detail=cer.details(data,MAIN,y,post)
        c,x,m,h,scaled=a.model_input(data,MAIN,y)
        detail["support"]=r.support(np.c_[c,scaled[:,0]],x,m,h,scaled[:,1],False)
        diag[label]=detail
        check(np.isclose(detail["models"]["primary"]["E"]["beta"],beta),"interaction")
        print("HOLD",label,detail["loss"]["E"],detail["leave"])
        for k,w in detail["models"].items():
            print("DETAIL",label,k,w["n"],g.show(w["E"]["beta"],w["E"]["p"],w["B"]["beta"],w["B"]["p"]))
    g.write(__file__,dict(tests=tests,parts=pieces,diag=diag,reference=matches),
            ["grain_date_screen","grain_calibrated","grain_validate"])


if __name__=="__main__":
    main()
