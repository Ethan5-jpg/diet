"""Post-selection dissection of PE history moderation.

Predefine three marginal and three mutually adjusted standardized tests on
PE change. Also compare dropping taxa, changing reference composition and
the matching prior, later and baseline-adjusted outcomes. Magnitudes from
different standardized proxies are not causal shares.
"""
import pe_core as p
import pe_stats as st
import numpy as np
from inventory import check
from itertools import combinations
from scipy.stats import norm,rankdata


def axis(ab,raw,eps=.0001):
    out={}
    for j,k in enumerate(p.LABELS):
        out[k]=np.log1p(raw[:,j]/eps)
        out["omit_"+k]=np.log1p(np.delete(raw,j,axis=1).sum(1)/eps)
    total=raw.sum(1)
    out["triad"]=np.log1p(total/eps)
    out["rank"]=norm.ppf((rankdata(total)-.5)/len(total))
    out["sum"]=total
    out["logratio"]=np.log(total+eps)-np.log(1-total+eps)
    out["community"]=np.log(total+eps)-np.log(ab+eps).mean(1)
    return {k:p.io.dosage(v) for k,v in out.items()}


def balances(raw,eps=1.e-4):
    a,b,c=np.log(raw+eps).T
    return p.io.dosage(np.c_[(a-b)/np.sqrt(2.),(a+b-2.*c)/np.sqrt(6.)])


def screen(r):
    xs=axis(r.ab,r.raw)
    check(np.allclose(xs["triad"][r.sel],r.z),"triad")
    z={k:v[r.sel] for k,v in xs.items()}
    m=np.column_stack([z[k] for k in p.LABELS])
    h=np.column_stack([r.z,balances(r.raw)[r.sel]])
    joint={}
    single={}
    omits={}
    primary=[]
    scores=[]
    all_tests=[]
    all_scores=[]
    for t,y in p.series(r.y).items():
        c=p.precov(r.c,r.d,r.y,t)
        each=single[t]={}
        effects={}
        for k,v in z.items():
            row,u,s=st.single(c,r.x,r.d,v,y,r.g)
            each[k]=row
            effects[k]=u
            if t=="change" and k in p.LABELS:
                primary.append(row["gap"])
                scores.append(s)
            all_tests.append(row["gap"])
            all_scores.append(s)
        omits[t]={k:st.compare(each["triad"]["gap"],effects["triad"],
                             each["omit_"+k]["gap"],effects["omit_"+k]) for k in p.LABELS}
        for key,f,names in (("three",m,p.LABELS),("balance",h,("total","R_B","RB_E"))):
            row,u,s=st.moderation(c,r.x,r.d,f,y,r.g,names)
            joint[t+"."+key]=row
            if key=="balance":
                b=np.array([row[n]["gap"]["beta"] for n in names])
                row["composition"]=p.st.wald(b[1:],u[:,1:])
            for i,k in enumerate(names):
                all_tests.append(row[k]["gap"])
                all_scores.append(s[i])
                if t=="change" and key=="three":
                    primary.append(row[k]["gap"])
                    scores.append(s[i])
    check(len(primary)==6,"primary")
    temp=[dict(p=r["p"]) for r in primary]
    st.signs(temp,scores)
    for a,b in zip(temp,primary,strict=True):
        b.update(max6=a["maxp"],holm6=a["holm"])
    st.signs(all_tests,all_scores)
    p.st.correct(list(joint["change.three"]["contrast"].values()),"holm3")
    p.st.correct(list(omits["change"].values()),"holm3")
    return dict(single=single,joint=joint,omits=omits,n=len(all_tests),
        correlations=np.corrcoef(np.c_[m,r.z].T).tolist(),
        detected=[p.count(v>0) for v in r.raw[r.sel].T])


def robust(r):
    other=r.t[p.co.STABLE].ne(1).to_numpy(bool)
    out={}
    for eps in (1.e-5,1.e-4,1.e-3):
        xs=axis(r.ab,r.raw,eps)
        mat=np.column_stack([xs[k][r.sel] for k in p.LABELS])
        for key,c,keep in (("full",r.c,np.ones(len(mat),bool)),("other",r.c,other),
                           ("basic",r.controls["basic"],np.ones(len(mat),bool))):
            z=xs["triad"][r.sel]
            q=c[keep]
            g=p.groups(r.g[keep])
            row,u,s=st.moderation(q,r.x[keep],r.d[keep],mat[keep],r.dy[keep],g,p.LABELS)
            item=st.single(q,r.x[keep],r.d[keep],z[keep],r.dy[keep],g)[0]
            out[str(eps)+"."+key]=dict(triad=item,joint=row)
    return out


def main():
    p.prepare()
    p.result("pe_windows")
    r=p.cohort()
    ans=screen(r)
    rob=robust(r)
    print("TESTS",ans["n"],"DETECTION",ans["detected"])
    for t,v in ans["single"]["change"].items():
        a=v["gap"]
        print(t,p.nums(v["stable"]["beta"],v["changed"]["beta"],a["beta"],*a["ci"],
              a["p"],a.get("holm6",1),a.get("max6",1),a["maxp"]))
    for name,j in ans["joint"].items():
        keys=p.LABELS if name.endswith(".three") else ("total","R_B","RB_E")
        print(name,p.nums(j["joint"]["p"],j["equality"]["p"],j.get("composition",{}).get("p",1),
                          *[a for k in keys for a in (j[k]["gap"]["beta"],j[k]["gap"]["p"])]))
    j=ans["joint"]["change.three"]
    for k in p.LABELS:
        v=j[k]
        a=v["gap"]
        h=ans["omits"]["change"][k]
        print("joint",k,p.nums(v["stable"]["beta"],v["changed"]["beta"],a["beta"],*a["ci"],
           a["holm6"],a["max6"],a["maxp"],h["beta"],h["p"],h["holm3"]))
    for k,v in j["contrast"].items():
        print("contrast",k,p.nums(v["beta"],*v["ci"],v["p"],v["holm3"]))
    for k,v in rob.items():
        print("sens",k,p.nums(v["triad"]["gap"]["beta"],*[v["joint"][n]["gap"]["beta"] for n in p.LABELS]))
    print("R",np.round(ans["correlations"],3))
    p.write(__file__,dict(table=ans,stress=rob,draws=st.DRAWS),["pe_windows"])


if __name__=="__main__":
    main()
