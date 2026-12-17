"""Do two-taxon interactions vary by the pre-existing five-year diet history?

Codes 1 (illness) and 2 (other reasons) are combined. This baseline answer
does not describe a change that occurred between the serum draws. Include
all lower terms and allow the early serum coefficient to vary by history.
Test group differences, not significance within one group only.
"""
import gbase as g
import gassay as u
import gserum as a
import gresample as r
import gproxy as z
import grain_calibrated as cal
import grain_recalibrate as rep
import grain_prior as early
from gbase import p,check
import numpy as np


def estimate(c,h,x,m,d,y,paired=True):
    u=np.c_[x,m]
    q=np.c_[c,d,u,u*d[:,None]]
    if paired:
        q=np.c_[q,y[:,0],d*y[:,0]]
    resp=y[:,1] if paired else y[:,1]-y[:,0]
    terms=x[:,None]*m
    both=np.c_[terms,terms*d[:,None]]
    if np.linalg.matrix_rank(np.c_[q,both])!=np.linalg.matrix_rank(q)+4:
        return
    b,w,loo=r.delete(q,both,resp,h)
    out={}
    for label,i in (("E",0),("B",1)):
        row={}
        for key,col in (("no",np.eye(4)[i]),("yes",np.eye(4)[i]+np.eye(4)[i+2]),
                        ("gap",np.eye(4)[i+2])):
            v=p.st.interval(b@col,w@col)
            v["leave"]=[float((loo@col).min()),float((loo@col).max())]
            row[key]=v
        out[label]=row
    out["joint"]=p.st.wald(b[2:],w[:,2:])
    return out


def main():
    g.prepare()
    p.check_codes()
    g.result("grain_recalibrate")
    base=g.result("grain_validate")
    t,q,h,c,obs=z.donor()
    v=a.inputs()
    check(not set(t[g.FAM])&set(v["family"]),"no donor overlap")
    pred=cal.learn(q,h,obs,v["t"],base["info"])
    x=v["x"].join(pred)
    x["plant"]=v["t"].x_predicted
    raw=u.readings(v["t"],[w[-1] for w in early.CASES])
    raw.update(v["classes"])
    pairs=[(key,lipid) for key,_,lipid in early.CASES]
    pairs+=[("proxy_"+key,lipid) for key,lipid in rep.CASES]
    pairs+=[(key,"pe") for key in ("bread","plant","proxy_allbread","proxy_grain_minus_veg")]
    eligible,d=p.cs.restrict(v["t"])
    rows={}
    tests={}
    for key,lipid in pairs:
        y=raw[lipid]
        q0=x[key].to_numpy(float)
        ok=eligible&np.isfinite(y).all(1)&np.isfinite(q0)
        rawx=q0[ok]
        group=d[ok]
        binary=key in a.CHOICES
        if ok.sum()<60 or min(group.sum(),len(group)-group.sum())<25:
            continue
        if binary and min(int(((group==i)&(rawx==j)).sum()) for i in (0,1) for j in (0,1))<10:
            continue
        fam=p.groups(v["family"][ok])
        w=a.exposure(rawx,binary)
        m=p.io.dosage(v["logs"][ok])
        resp=p.scaled(y[ok])
        for method,ctl in (("conditional","c"),("delta","c"),("basic","basic")):
            ans=estimate(v[ctl][ok],fam,w,m,group,resp,method!="delta")
            if ans is None:
                continue
            name=key+"|"+lipid+"|"+method
            rows[name]=dict(n=len(w),changed=int(group.sum()),fit=ans)
    for term in ("gap","no","yes","joint"):
        vals=[z["fit"][term] for z in rows.values()] if term=="joint" else [
              z["fit"][k][term] for z in rows.values() for k in g.SPECIES]
        tests[term]=a.correct(vals,len(pairs)*(3 if term=="joint" else 6))
        print("HISTORY",term,tests[term])
    for name,w in rows.items():
        ans=w["fit"]
        if name.endswith("conditional") or min(ans[k]["gap"]["p"] for k in g.SPECIES)<.02:
            print("STRATA",name,w["n"],w["changed"],g.show(*[v for k in g.SPECIES
                  for v in (ans[k]["no"]["beta"],ans[k]["yes"]["beta"],ans[k]["gap"]["beta"],
                  ans[k]["gap"]["p"],ans[k]["gap"]["holm"])],ans["joint"]["p"]))
    g.write(__file__,dict(tests=tests,rows=rows,pairs=pairs),["grain_recalibrate","grain_validate"])


if __name__=="__main__":
    main()
