"""Paired diaries and paired stools outside the serum households.

Ask whether explicitly heated vegetable items track microbial change, how
they compare with salad and unmarked items, and if the slopes differ by
history. Tests compare standardized coefficients using paired household
influences. No PE is imputed in this panel.
"""
import pe_core as p
import pe_stats as st
import pe_longitudinal as ln
import pe_preparation as prep
import pe_records as rec
import numpy as np
import pandas as pd
from inventory import check,PID

NAMES=("triad",*p.LABELS)
PARTS=("hot","salad","unknown")
MAIN=("all_fiber","hot_weight","hot_fiber","hot_days","salad_weight","salad_fiber",
    "unknown_weight","unknown_fiber","alt_weight","alt_fiber")


def diary(t):
    q=rec.da.daily(t)
    tables=[]
    for stage,prefix in ((p.co.FIRST,""),(p.co.AWAY,"r_")):
        a=q.loc[q.research_stage.eq(stage)]
        days=a.groupby(PID).agg(start=("date","min"),end=("date","max"),n=("date","size"))
        h=days.reindex(t.index)
        check(h.start.eq(t[prefix+"first"]).all() and h.end.eq(t[prefix+"last"]).all()
              and h.end.lt(t[prefix+"gut_date"]).all(),"dated diary")
        frames=[]
        for k in range(0,len(t),390):
            v=t.iloc[k:k+390]
            b=a.loc[a[PID].isin(v.index)]
            food=prep.events(v,b)
            table=prep.table(b,food)[0]
            other=prep.table(b,food,"union")[0]
            table["alt_weight"]=other.hot_weight
            table["alt_fiber"]=other.hot_fiber
            frames.append(table)
        tables.append(pd.concat(frames).reindex(t.index))
    return tables


def analyze(pre,post,c,g,delta,allow,d):
    change=post-pre
    slopes={}
    contrast={}
    history={}
    for key in MAIN:
        a=change[key].to_numpy(float)
        ok=np.isfinite(a)
        x=p.io.dosage(a[ok])
        use=ok&allow
        v=d[use]
        u=p.io.dosage(a[use])
        eff={}
        for name,y in zip(NAMES,delta.T,strict=True):
            row,inf=st.test(c[ok],x,y[ok],p.groups(g[ok]))
            row.update(n=len(x))
            tag=key+"."+name
            slopes[tag]=row
            eff[name]=(row,inf)
            b,q,*_=p.st.fit(np.c_[c[use],v],np.c_[u,u*v],y[use],p.groups(g[use]))
            out=p.st.interval(b[1],q[:,1])
            out.update(n=len(v),stable=float(b[0]),changed=float(b.sum()))
            history[tag]=out
        for i,j in ((1,2),(1,3),(2,3)):
            contrast[key+"."+NAMES[i]+"-"+NAMES[j]]=st.compare(*eff[NAMES[i]],*eff[NAMES[j]])
    joint={}
    for measure in ("weight","fiber"):
        columns=[a+"_"+measure for a in PARTS]
        val=change[columns].to_numpy(float)
        ok=np.isfinite(val).all(1)
        x=p.io.dosage(val[ok])
        for name,y in zip(NAMES,delta.T,strict=True):
            b,q,*_=p.st.fit(c[ok],x,y[ok],p.groups(g[ok]))
            for h,k in enumerate(PARTS):
                u=p.st.interval(b[h],q[:,h])
                u.update(n=len(x))
                joint[k+"_"+measure+"."+name]=u
            for i in (1,2):
                u=p.st.interval(b[0]-b[i],q[:,0]-q[:,i])
                joint["vs_"+PARTS[i]+"_"+measure+"."+name]=u
    for table in (slopes,contrast,history,joint):
        p.st.correct(list(table.values()),"holm")
    return dict(slopes=slopes,contrast=contrast,history=history,joint=joint)


def main():
    p.prepare()
    ref=p.result("pe_tracking")
    p.result("pe_food_follow")
    t,q,g,c,dy=ln.paired()
    pre,post=diary(t)
    allow,_,d=ln.history(t,q)
    out=analyze(pre,post,c,g,dy[:,2:],allow,d)
    check(np.isclose(out["slopes"]["all_fiber.adolescentis"]["beta"],
                     ref["rows"]["log"]["beta"]),"reference slope")
    for h,table in out.items():
        print("GRID",h,len(table))
        for key,v in table.items():
            if h=="slopes" or v["p"]<.05 or (h=="history" and key.startswith("hot_weight")):
                print(h,key,v.get("n","-"),p.nums(v["beta"],*v["ci"],v["p"],v["holm"]),
                     p.nums(v["stable"],v["changed"]) if "stable" in v else "")
    p.write(__file__,out,["pe_tracking","pe_food_follow"])


if __name__=="__main__":
    main()
