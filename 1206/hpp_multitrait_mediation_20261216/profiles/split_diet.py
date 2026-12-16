"""Stress-test a high-UPF, low-fibre contrast using disjoint diary blocks.

Train a new microbial score on A in discovery and use B as the exposure in
evaluation, then reverse direction. Repeat with chronological and alternating
blocks. Require both directions and both splits to agree in both panels.
Freeze all-diary discovery coefficients for a separate within-person check.
No response or second visit is used in training. All estimates exploratory.
    python -B profiles/split_diet.py
"""
from pathlib import Path
import os
import sweep as s
import patterns as p
import repeated
import numpy as np
import pandas as pd
from scores import confounders,train_score,apply_score
from paths import adjusted,clipped,zscore,orthogonal,many,family_test
from inventory import WORK,FAM,check,write,sha
from features import load
from diary import splits
from transfer import second
from longitudinal import SHIFT

OUT=WORK/"split_diet"
BREAKS=("chronological","alternating")
AXES=np.array([[1.,1.],[-1.,1.]])


def calibration(values):
    y=clipped(values)
    mu,sd=y.mean(0),y.std(0)
    check(sd.min()>1.e-8,"diet variation")
    return mu,sd


def axes(v,cal):
    mu,sd=cal
    return ((v-mu)/sd)@AXES


def train(tr,a,x,cal):
    check(tr.role.eq("discovery").all() and len(a)==len(x)==len(tr),"discovery")
    c=confounders(tr,np.ones(len(tr),bool))
    return train_score(a,axes(x,cal)[:,0],c)


def exposures(data,d,daily,ab):
    check(data.index.is_unique and data.groupby(FAM).role.nunique().max()==1,"family separation")
    idx=data.index.get_indexer(d.index)
    ok=data.role.eq("discovery").to_numpy()&data.days.ge(6).to_numpy()
    t=data.loc[ok]
    check((idx>=0).all() and not set(t[FAM])&set(d[FAM]) and d.role.isin(s.EVAL).all(),"held-out people")
    cal=calibration(t[list(p.X)].to_numpy(float))
    usable=d.days.ge(6).to_numpy()
    rows={}
    diagnostics={}
    for rule in BREAKS:
        blocks=splits(daily,rule).reindex(data.index)
        check(np.array_equal(blocks.notna().all(1),data.days.ge(6)),"split eligibility")
        def get(side):
            return blocks[[x+"_"+side for x in p.X]].to_numpy(float)
        pairs=[]
        for learn,test in [("A","B"),("B","A")]:
            spec=train(t,ab[ok],get(learn)[ok],cal)
            score=apply_score(ab[idx],spec)
            x=axes(get(test)[idx],cal)
            rows[rule+"_"+learn]=np.column_stack([x,score])
            pairs.extend([x[usable,0],score[usable]])
        cc=np.corrcoef(pairs)
        diagnostics[rule]=dict(exposure=float(cc[0,2]),microbe=float(cc[1,3]))
    return rows,usable,cal,diagnostics


def evaluate(d,valid,rows,targets):
    check(d.role.nunique()==1 and d.role.iloc[0] in s.EVAL,"one role")
    out={}
    for tag,(u,f) in targets.items():
        use=valid&s.common_rows(d)&np.isfinite(u)
        cgm=tag in ("meanCGM","trained_CGM")
        if cgm:
            use &= d.device.notna().to_numpy()
        t=d.loc[use]
        g,fams=pd.factorize(t[FAM])
        if len(fams)<100:
            continue
        controls=p.controls(t,cgm,None if f is None else f[use])
        for model,c in zip(s.MODEL,controls,strict=True):
            slot=out[tag+"/"+model]=dict(n=len(t),families=len(fams),estimates={})
            for label,values in rows.items():
                v=zscore(clipped(np.column_stack([values[use],u[use]])))
                q=orthogonal(np.column_stack([c,v[:,1]]))
                r=many(q,v[:,0],v[:,2],v[:,3],g)
                slot["estimates"][label]={k:float(np.asarray(r[k]).item()) for k in ["a","b","ab","joint"]}
    return out


def compare(results):
    items={}
    for tag in p.TARGETS:
        for cov in s.MODEL:
            key=tag+"/"+cov
            items[key]=dict(p=1.,available=False)
            if not all(key in results[role] for role in s.EVAL):
                continue
            rows=[list(results[role][key]["estimates"].values()) for role in s.EVAL]
            v=[u for block in rows for u in block]
            check(len(v)==8,"paired directions")
            ok=min(z["a"] for z in v)>0 and (min(z["b"] for z in v)>0 or max(z["b"] for z in v)<0)
            rv=max(z["joint"] for z in v) if ok else 1.
            limits=[[min(z["ab"] for z in group),max(z["ab"] for z in group)] for group in rows]
            items[key]=dict(p=rv,limits=limits,available=True)
    h=adjusted([v["p"] for v in items.values()])
    for r,z in zip(items.values(),h,strict=True):
        r["holm"]=float(z)
    return items


def change(t,cal,delta):
    """Regress within-person score changes on dietary changes with frozen units."""
    check((t["last"]<t.gut_date).all() and (t.gut_date<t.r_first).all()
          and (t.r_last<t.r_gut_date).all(),"visit order")
    diet=t[list(p.X)].to_numpy(float)
    later=t[["r_"+k for k in p.X]].to_numpy(float)
    v=zscore(clipped(np.column_stack([axes(later,cal)-axes(diet,cal),delta])))
    c=np.column_stack([confounders(t,np.ones(len(t),bool)),t.holdout,clipped(t[SHIFT].to_numpy(float))])
    g,ids=pd.factorize(t[FAM])
    check(len(ids)>=100,"paired families")
    h=clipped(t[["d_carb","d_protein","d_sodium"]].to_numpy(float))
    out={}
    for model,more in [("simple",c),("other_axis",np.column_stack([c,v[:,1]])),
                       ("nutrients",np.column_stack([c,v[:,1],h]))]:
        q=orthogonal(more)
        x,y=(v-q@(q.T@v))[:,[0,2]].T
        b=x@y/(x@x)
        infl=x*(y-b*x)/(x@x)
        val,sd,_=family_test(b,infl[:,None],g,len(ids),q.shape[1]+1)
        out[model]=dict(slope=float(b),p=float(val[0]),se=float(sd[0]))
    for r,u in zip(out.values(),adjusted([q["p"] for q in out.values()]),strict=True):
        r["holm"]=float(u)
    return dict(n=len(t),families=len(ids),results=out)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=p.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(p.__file__)) and
          s.check_dirs()==s.get(s.SAVETO/"checks.json")["code"],"discovery code")
    data=s.joined()
    d,y=p.prepare()
    ab,names=s.abundance(data)
    rows,valid,cal,diag=exposures(data,d,load("days.parquet"),ab)
    print("BLOCKS",diag,flush=True)
    results={}
    for role in s.EVAL:
        take=d.role.eq(role).to_numpy()
        view={k:(v[take],None if f is None else f[take]) for k,(v,f) in y.items()}
        results[role]=evaluate(d.loc[take],valid[take],{k:v[take] for k,v in rows.items()},view)
    pairs=compare(results)
    for k,v in pairs.items():
        if v["available"]:
            n=[results[role][k]["n"] for role in s.EVAL]
            print("%-24s %d/%d [%+.5f,%+.5f] [%+.5f,%+.5f] H%.5g"%(k,*n,*v["limits"][0],*v["limits"][1],v["holm"]))
        else:
            print(k,"insufficient")
    t=repeated.visits(d.loc[d.r_ordered].copy())
    t=t.dropna(subset=["d_carb","d_protein","d_sodium"])
    idx=data.index.get_indexer(t.index)
    check(idx.min()>=0 and t.role.isin(s.EVAL).all(),"second visit alignment")
    mask=data.role.eq("discovery").to_numpy()&data.days.ge(6).to_numpy()
    tr=data.loc[mask]
    spec=train(tr,ab[mask],tr[list(p.X)].to_numpy(float),cal)
    delta=apply_score(second(t,names),spec)-apply_score(ab[idx],spec)
    r=change(t,cal,delta)
    print("WITHIN",r,flush=True)
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),results=results,
                    pairs=pairs,within=r,training=len(tr),diagnostic=diag))
    print("SPLIT VERIFIED",sha(dest))


if __name__=="__main__":
    main()
