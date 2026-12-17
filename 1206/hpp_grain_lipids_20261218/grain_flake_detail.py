"""Map the combined flake question to prespecified diary descriptors.

These mutually exclusive labels describe products, not ingredients. Separate
the measured density contrast from any consumption. Quantify residual
association of the question with stool after controlling observed components.
Never print individual records, products, or small cells.
"""
import gbase as g
import gfood as f
import glabels as l
import gsplit as s
import gcohort as h
import gserum as a
import gresample as r
import grain_track as tr
from gbase import p,PID,check
import numpy as np
import pandas as pd

PARTS=("bran","explicit_cornflake","corn","fiber","other_flake","sweet","residual")


def classify(names):
    pats=(r"\b(?:bran(?:flakes?)?|all[ -]?bran|wheat[ -]?bran)\b",
          r"\b(?:corn|maize)[ -]?flakes?\b",r"\b(?:corn|maize)\b",
          r"\b(?:fib(?:er|re)[ -]?(?:1|one|rich|plus)?|psyllium)\b",
          r"\bflakes?\b",r"\b(?:chocolate|honey|sugar|sweetened|cocoa)\b")
    rules=[names.str.contains(k,regex=True,na=False).to_numpy(bool) for k in pats]
    return np.select(rules,PARTS[:-1],default=PARTS[-1])


def labels(t,days,ev,col):
    x=f.grain_rows(ev,days)
    x=x.loc[l.assign(x,col)[0].eq("cereal_other")].copy()
    x["part"]=classify(x[col])
    u=x.groupby([PID,"part"]).value.sum().unstack(fill_value=0.)
    w=u.reindex(index=t.index,columns=PARTS,fill_value=0.)
    base=l.build(t,days,ev,col)[0]
    i=l.NAMES.index("cereal_other")+1
    check(np.allclose(base[:,i],w.sum(axis=1)),"all residual cereal")
    return w,np.delete(base,i,axis=1)


def collapse(w):
    use=w.gt(0).sum()>=30
    cols=list(w.columns[use])
    pool=w[w.columns[~use]].sum(axis=1)
    x=w[cols].copy()
    if pool.gt(0).sum()>=30:
        x["pooled"]=pool
    elif pool.sum()>0:
        largest=x.gt(0).sum().idxmax()
        x[largest]+=pool
        x=x.rename(columns={largest:largest+"_plus_rare"})
    check(np.allclose(x.sum(axis=1),w.sum(axis=1)),"cereal pooling")
    return x


def estimates(c,h,x,y):
    b,d,_=r.delete(c,x,y,h)
    return [p.st.interval(v,u) for v,u in zip(b,d.T)]


def evaluate(c,h,q,w,other,m):
    yes=q>0
    u=collapse(w)
    out={}
    for j,k in enumerate(u):
        v=u[k].to_numpy(float)
        z=estimates(c,h,q[:,None],v)[0]
        enough=min((v[yes]>0).sum(),(v[~yes]>0).sum())>=10
        out[k]=dict(n=g.count(v>0),assoc=z,
                    yes=float(v[yes].mean()) if enough else None,no=float(v[~yes].mean()) if enough else None,
                    share=float(v[yes].sum()/u.loc[yes].to_numpy().sum()) if enough else None)
    x=u.to_numpy(float)
    report={}
    for j,key in enumerate(g.SPECIES):
        y=m[:,j]
        simple=estimates(c,h,q[:,None],y)[0]
        joint=estimates(c,h,np.c_[q,x],y)
        food=estimates(np.c_[c,other],h,x,y)
        use=estimates(np.c_[c,other],h,(x>0).astype(float),y)
        part=[]
        for name,b,each,eat in zip(u,joint[1:],food,use):
            path=out[name]["assoc"]["beta"]*b["beta"]
            part.append(path)
            out[name][key]=dict(given=b,additional=each,presence=eat,component=float(path))
        diff=simple["beta"]-joint[0]["beta"]
        check(abs(diff-sum(part))<1.e-8,"report decomposition")
        report[key]=dict(before=simple,after=joint[0],difference=float(diff))
    return dict(report=report,parts=out)


def main():
    g.prepare()
    old=g.result("grain_validate")
    g.result("grain_track")
    g.result("grain_cereal")
    pair,*_=s.two_visits()
    t,days,gid,c=h.other_families(pair)
    q=p.co.survey(t)
    x=a.reports(q).flakes
    ok=tr.before(t,days,q,t.gut_date)&x.notna().to_numpy()
    t=t.loc[ok]
    x=x.loc[ok].to_numpy(float)
    days=days.loc[days[PID].isin(t.index)]
    gid=p.groups(gid[ok])
    c=c[ok]
    v=a.inputs()
    ab,idx=p.pa.sf.stool(t,v["taxa"])
    check(idx.equals(t.index) and not set(t[g.FAM])&set(v["family"]),"independent")
    m=p.io.dosage(g.logeb(ab,v["taxa"]))
    ev=h.load(t,days)
    rows={}
    for col in ("full","short"):
        w,other=labels(t,days,ev,col)
        obj=evaluate(c,gid,x,w,other,m)
        rows[col]=obj
        print("GROUP",col,len(t),g.count(x>0))
        for k,values in obj["report"].items():
            check(np.isclose(values["before"]["beta"],old["first"]["flakes."+k]["beta"]),"matched report")
            print("QUESTION",k,g.show(values["before"]["beta"],values["after"]["beta"],
                  values["after"]["p"],values["difference"]))
    for mode in ("given","additional","presence"):
        tests=[item[k][mode] for u in rows.values() for item in u["parts"].values() for k in g.SPECIES]
        print("SLOTS",mode,a.correct(tests,4*len(PARTS)))
    a.correct([v["assoc"] for u in rows.values() for v in u["parts"].values()],2*len(PARTS))
    for col,w in rows.items():
        for name,part in w["parts"].items():
            y=part["assoc"]
            print("FOOD",col,name,part["n"],g.show(y["beta"],y["holm"]),
                  "NA" if part["share"] is None else g.show(part["yes"],part["no"],part["share"]))
            for k in g.SPECIES:
                r0=part[k]
                print("STOOL",k,g.show(r0["component"]),*[g.show(r0[b]["beta"],r0[b]["p"],r0[b]["holm"])
                      for b in ("additional","presence")])
    g.write(__file__,dict(n=len(t),yes=g.count(x>0),rows=rows),
            ["grain_validate","grain_track","grain_cereal"])


if __name__=="__main__":
    main()
