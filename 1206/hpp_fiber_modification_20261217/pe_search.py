"""Does the PE history result survive repeating the class search in training?

For each split rank eligible class changes using only training households.
Compare a fixed PE target with selection of class alone or of class, proxy
and controls. Use a separate within-fold training mean as a benchmark.
Fold-level loss differences for changing targets describe a selection rule,
not out-of-sample performance of PE itself. No external replication claimed.
"""
import study_io as io
import panels as pa
import class_shift as cs
import lysope_specificity as lp
import selected_cv as sc
import locked_cv as cv
import numpy as np
import pandas as pd
from paths import orthogonal
from inventory import FAM,check

LABEL=("pe","full","plant")
DRAWS=4999
SEED=41178


def design(c,v,d,tr):
    x,h=cv.scale(v,tr).T
    base=np.c_[c,d,x,h,x*h,d*x,d*h]
    term=(x*h*d)[:,None]
    return base,term


def rank(c,term,y,tr,g):
    q=orthogonal(np.c_[np.ones(int(tr.sum())),c[tr]])
    x=term[tr,0]
    z=y[tr]
    score=(x-q@(q.T@x))*(z-q@(q.T@z))
    block=np.bincount(g[tr],weights=score)
    return float(abs(block.sum())/max(1.e-9,np.linalg.norm(block)))


def compare(base,v,y,tr,penalty):
    c=cv.scale(base,tr)
    mu=y[tr].mean()
    fit=mu+c@cv.solve(c,y-mu,tr,penalty)
    z=v-v[tr].mean(0)
    partial=cv.scale(z-c@cv.solve(c,z,tr,.05),tr)
    correction=partial@cv.solve(partial,y-fit,tr,.35)
    w=np.c_[y-mu,y-fit,y-fit-correction]
    if penalty==.05:
        check(np.allclose(sc.fitted(base,v,y,tr),np.c_[fit,fit+correction]),"prediction transfer")
    # Normalize all three losses by the same training change variance.
    return np.square(w[~tr]/y[tr].std(ddof=1))


def summary(loss,g):
    scores=loss.sum(0)
    agg=np.zeros((int(g.max())+1,3))
    np.add.at(agg,g,scores)
    rng=np.random.default_rng(SEED)
    w=rng.multinomial(len(agg),np.ones(len(agg))/len(agg),size=DRAWS)
    draws=w@agg
    obs=agg.sum(0)
    def ratio(i,j):
        r=100*(1-draws[:,i]/draws[:,j])
        return dict(pct=float(100*(1-obs[i]/obs[j])),ci=np.quantile(r,[.025,.975]).tolist())
    return dict(base_v_mean=ratio(1,0),added_v_mean=ratio(2,0),gain=ratio(2,1),
                wins=int((loss[:,:,2].sum(1)<loss[:,:,1].sum(1)).sum()),
                evaluations=int(np.sum(loss[:,:,0]>0)))


def run(groups,cov,features,d,pairs):
    names=("fixed","select_class","select_all")
    chosen={key:[] for key in names}
    store={(name,r):np.zeros((len(sc.SEEDS),len(groups),3)) for name in names for r in (.05,1.,10.)}
    searched=[]
    for b,seed in enumerate(sc.SEEDS):
        folds=cv.folds(groups,seed)
        for j in range(cv.FOLDS):
            tr=folds!=j
            ranks={}
            for trait,pair in pairs.items():
                use=np.isfinite(pair).all(1)
                learn=use&tr
                if len(np.unique(groups[learn]))<45 or min(d[learn].sum(),(1-d[learn]).sum())<18:
                    continue
                y=pair[use,1]-pair[use,0]
                if y[tr[use]].std()<1.e-8:
                    continue
                for ph,c in cov.items():
                    for food,v in features.items():
                        base,term=design(c[use],v[use],d[use],tr[use])
                        key=trait,ph,food
                        ranks[key]=rank(base,term,y,tr[use],groups[use])
            searched.append(len(ranks))
            choice={"fixed":LABEL,"select_class":max((k for k in ranks if k[1:]==LABEL[1:]),key=ranks.get),
                    "select_all":max(ranks,key=ranks.get)}
            for key,(trait,ph,food) in choice.items():
                chosen[key].append((trait,ph,food))
                y=pairs[trait]
                use=np.isfinite(y).all(1)
                test=use&~tr
                base,term=design(cov[ph][use],features[food][use],d[use],tr[use])
                for penalty in (.05,1.,10.):
                    loss=compare(base,term,y[use,1]-y[use,0],tr[use],penalty)
                    store[key,penalty][b,test]=loss
        print("SPLIT",b+1,flush=True)
    rows={key+"."+str(r):summary(v,groups) for (key,r),v in store.items()}
    frequencies={k:dict(pe=int(sum(q[0]=="pe" for q in v)),exact=int(sum(q==LABEL for q in v))) for k,v in chosen.items()}
    return dict(rows=rows,selected=frequencies,grid=[min(searched),max(searched)])


def main():
    io.preflight()
    io.result("selected_cv")
    io.result("class_shift")
    a,t,(_,waves,_,parts),ab=pa.serum()
    traits,_=cs.panels(t,waves,parts[-2][("lipid","fiber")])
    ok,d=cs.restrict(t)
    g=pd.factorize(t.loc[ok,FAM])[0]
    proxy=lp.exposures(t,parts)["extended"]
    x=a.raw[:,0]
    h=a.raw[:,3]
    # Extended proxy is a frozen external calibration. Reconstruct its
    # untrimmed predictions before fold-specific clipping.
    src=lp.ld.foods.food_matrix(t,*parts[:3])
    val=lp.ld.foods.calibrated(src,np.arange(len(src[0])))[:,0]
    check(np.allclose(io.dosage(val),proxy),"calibration")
    features=dict(plant=np.c_[x,h][ok],extended=np.c_[val,h][ok])
    # Start with raw clinical size measures, trim using the training fold.
    cov={"basic":a.controls["basic"][ok],
         "full":np.c_[a.controls["basic"],pa.risk.habits(t),t[pa.risk.SIZE].to_numpy(float)][ok]}
    result=run(g,cov,features,d[ok],{k:v[ok] for k,v in traits.items()})
    print("CLASS",result["grid"],result["selected"])
    for k,r in result["rows"].items():
        print(k,r["wins"],r["evaluations"],*[round(q,5) for w in ("gain","added_v_mean")
                                             for q in (r[w]["pct"],*r[w]["ci"])])
    io.save(__file__,dict(seed=SEED,draws=DRAWS,**result),
            ["panels.py","interaction_stats.py","lysope_detail.py","lysope_specificity.py",
             "selected_cv.py","history_panel.py","class_shift.py","multi_score.py","locked_cv.py",
             "dxa_timing.py","trajectory.py","after_stool.py","schedule_check.py","dxa_regions.py"],
            ["selected_cv","class_shift"])


if __name__=="__main__":
    main()
