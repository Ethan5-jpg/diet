"""Are the changed amounts of cooked vegetable items broadly shared?

Check the two repeated survey contrasts on equal-day mean cooked item amounts.
Classify soup separately. Do not output small-cell summaries or food labels.
"""
import pe_core as p
import pe_records as rec
import pe_food_follow as feed
import pe_expanded as ex
import pe_stability as robust
import numpy as np
import pandas as pd
from inventory import FAM,check

METRICS=["hot_weight","hot_fiber","hot_days","salad_weight","broad_weight","broad_fiber"]


def analyze(h,flags,q1):
    t=h.loc[flags["repeated"]].copy()
    t["gut_date"]=pd.NaT
    q=rec.da.daily(t)
    first,last=[feed.frames(t,q.loc[q.research_stage.eq(stage)]) for stage in (p.co.FIRST,p.co.AWAY)]
    out={}
    for k in ("new","repeated"):
        ok=flags[k].loc[t.index]&np.isfinite(first[METRICS]+last[METRICS]).all(axis=1)
        d=q1.loc[t.index[ok],p.co.STABLE].ne(0).to_numpy(float)
        if min(d.sum(),len(d)-d.sum())<10:
            continue
        pre,post=[z.loc[ok,METRICS].to_numpy(float) for z in (first,last)]
        g=p.groups(t.loc[ok,FAM])
        v=robust.analyze(pre,post,d,g)
        out[k]=v
        print("SIZE",k,v["n"],v["nf"],v["positive"],v["successful"],flush=True)
        for j,tag in enumerate(METRICS):
            print("INFL",k,tag,p.nums(v["influence"][j],v["same_sign"][j]))
            for i,b in enumerate(robust.NAMES[:3]):
                print(k,tag,b,p.nums(*[w[i][j] for w in v["estimate"]],*[z[2][i][j] for z in v["interval"]]))
    return out


def main():
    p.prepare()
    ref=p.result("pe_food_follow")
    p.result("pe_stability")
    h,q0,q1,p0,p1=ex.pool()
    flags=ex.subsets(q0,q1,p0,p1)
    out=analyze(h,flags,q1)
    if "new" in out:
        a=ref["history"]["new.hot_weight"]
        if a["n"]==out["new"]["n"]:
            check(np.isclose(out["new"]["estimate"][1][0][0],np.diff(a["yes"])[0]),"paired weights")
    p.write(__file__,dict(data=out,names=METRICS,draws=robust.DRAWS,seed=robust.SEED),
            ["pe_food_follow","pe_stability"])


if __name__=="__main__":
    main()
