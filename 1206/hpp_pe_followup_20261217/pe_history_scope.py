"""Expand history-specific family inference across diet measures and PE.

Retain all 216 portion-test hypotheses (coefficient scale here, identical
t values). Add both change and baseline-adjusted models for the original
triad across 10 food measures, PE, five constituents and the PE average
excluding 36:3. Also retain the fit without the target molecule on the
same participants. The maximum is internal to this post hoc grid.
"""
import pe_core as p
import pe_history_slopes as hs
import numpy as np
import pandas as pd
from inventory import check

TRAIT="pe_36:3"
FORM=hs.w.ck.COOK
FOCAL=(FORM,"item")
ENDPOINTS=("PE","pe_34:2","pe_36:1","pe_36:2","pe_36:3","pe_36:4","omit_pe_36:3")


def inputs(r):
    w=hs.w
    frames=w.prep.attach(r)[0]["full"]
    foods={k:np.log1p(v) for k,v in w.ck.codes(r.t).items()}
    total=w.lip.sz.diets(r)["veg"][0]
    check(np.allclose(total,frames.all_fiber.to_numpy(float),equal_nan=True),"same vegetable diaries")
    q=w.lip.sz.veg
    diary=q.means(r.t,q.daily(r.t,p.co.AWAY))
    foods.update(estimate=r.t.x_predicted.to_numpy(float),
                 item=frames.hot_weight.to_numpy(float),veg=total,
                 diary=diary.density.where(diary.days.ge(3)).to_numpy(float))
    candidates=w.lip.panels(r)
    traits={k:candidates[k] for k in ENDPOINTS}
    m=r.raw[r.sel]
    markers=dict(T=m.sum(1),RE=m[:,0]+m[:,2],E=m[:,2])
    check(len(foods)==10 and sum(np.isfinite(foods["diary"]))==84,"all foods")
    return foods,markers,traits


def combinations(food,trait):
    # The 216 earlier tests comprise exactly two foods, one molecule,
    # three markers, four phases, three nuisance designs, three contrasts.
    focus=food in FOCAL and trait==TRAIT
    for label in (("T","RE","E") if focus else ("T",)):
        for clock in (("prior","follow","change","conditioned") if focus else ("change","conditioned")):
            yield label,clock,focus


def expand(r,original):
    foods,markers,targets=inputs(r)
    allsigns=2*np.random.default_rng(hs.SEED).integers(0,2,size=(hs.w.DRAWS,r.nf),dtype=np.int8)-1
    bound=np.zeros(len(allsigns))
    small=bound.copy()
    rows={}
    seen={}
    skipped=[]
    for food,a in foods.items():
        for trait,pair in targets.items():
            ok=np.isfinite(a)&np.isfinite(pair).all(1)
            d=r.d[ok]
            if any((d==j).sum()<15 or ((a[ok]>0)&(d==j)).sum()<10 for j in (0,1)):
                skipped.append([food,trait])
                continue
            g,idx=pd.factorize(r.g[ok])
            x=p.io.dosage(a[ok])
            y=p.scaled(pair[ok])
            base=r.controls["basic"][ok]
            full=r.c[ok]
            cases=dict(shared=full,basic=np.c_[base,base*d[:,None]],split=np.c_[full,full*d[:,None]])
            for label,phase,focus in combinations(food,trait):
                z=p.io.dosage(np.log1p(markers[label][ok]/.0001))
                target=p.series(y)[phase]
                for model,c in cases.items():
                    v,t=hs.contrasts(p.precov(c,d,y,phase),x,z,d,target,g,allsigns[:,idx],1.)
                    bound=np.maximum(bound,t)
                    if focus:
                        small=np.maximum(small,t)
                    for role,w in v.items():
                        k=".".join((food,trait,label,model,phase,role))
                        if focus:
                            old=".".join(("form" if food==FORM else "item",label,model,phase,role))
                            ref=original[old]
                            check(np.isclose(w["t"],ref["t"]) and w["wild"]==ref["wild"],"same restricted test")
                            seen[old]=k
                        rows[k]=dict(w,n=len(x))
        print("FINISH",food,len(rows),flush=True)
    check(set(seen)==set(original) and len(seen)==216,"all focal tests")
    check(len(rows)+len(skipped)*18==1440,"family size")
    p.st.correct(list(rows.values()),"holm")
    h=p.adjusted([z["wild"] for z in rows.values()])
    for v,w in zip(rows.values(),h):
        v["wide_holm"]=float(w)
        v["wide_max"]=float((1+np.sum(bound>=abs(v["t"])-1.e-10))/(1+len(bound)))
    for old,new in seen.items():
        a=rows[new]
        m=(1+np.sum(small>=abs(a["t"])-1.e-10))/(1+len(small))
        check(m==original[old]["maximum"] and a["wide_max"]>=m,"nested maxima")
    return rows,skipped


def main():
    p.prepare()
    old=p.result("pe_history_slopes")["rows"]
    p.result("pe_lipids")
    rows,excluded=expand(p.cohort(),old)
    print("SCOPE",len(rows),len(excluded),*[sum(v[k]<.05 for v in rows.values())
            for k in ("holm","wide_max","wide_holm")])
    for key,v in rows.items():
        diet,trait,axis,model,phase,role=key.split(".")
        if (min(v["wide_max"],v["wide_holm"])<.10 or (diet==FORM and axis=="T" and
            phase in ("change","conditioned") and role in ("yes","gap") and
            (trait==TRAIT or (model=="shared" and (role=="yes" or trait in ("PE","omit_pe_36:3")))))):
            print("SENS",key,v["n"],p.nums(v["beta"],*v["ci"],v["t"],v["holm"],v["wild"],
                  v["wide_max"],v["wide_holm"]))
    p.write(__file__,dict(rows=rows,excluded=excluded,seed=hs.SEED,draws=hs.w.DRAWS),
        ["pe_history_slopes","pe_lipids"])


if __name__=="__main__":
    main()
