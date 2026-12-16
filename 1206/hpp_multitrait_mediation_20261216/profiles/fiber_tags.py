"""Serum triacylglycerol pattern diagnostics for the dietary fiber score.

Exclude the three previously selected species. Fit per-person log-abundance
contrasts for carbon number, double bonds and odd chain sum simultaneously.
Confirm using discovery-normalized ranks (including observed zeros), and a
strict subset with earlier routine lipid tests. This remains a comparison
to a sample taken BEFORE stool, not evidence of a prospective mediator.
    python -B profiles/fiber_tags.py
"""
import os
from pathlib import Path
import sweep as s
import fiber_anchor as anchor
import fiber_calendar as fc
import numpy as np
import pandas as pd
from inventory import FAM, WORK, check, sha, write
from lipid_family import PRIOR, targets, norm
from paths import clipped, adjusted, zscore, many, orthogonal
from scores import confounders
from labs import aggregate
from phenotypes import read_clinical

OUT=WORK/"fiber_tags"
SCALES=("log","ranks")
AXES=("overall","carbon","unsaturation","odd")
MODELS=("common","size","full")
ROLES=(*s.EVAL,"pooled")


def design(labels):
    check(not set(labels)&PRIOR and len(labels)==len(set(labels)),"prior or duplicate TAG")
    c,u=np.array([list(map(int,k.split(":"))) for k in labels],float).T
    arr=np.column_stack([np.ones(len(c)),zscore(np.column_stack([c,u,c%2]))])
    check(len(c)>=8 and np.linalg.matrix_rank(arr)==4,"TAG design")
    return arr


def regress(values,h):
    """Complete-case log slopes are invariant to scaling every species equally."""
    check(values.shape[1]==len(h),"species order")
    result=np.full((len(values),h.shape[1]),np.nan)
    valid=np.isfinite(values)
    for i in np.flatnonzero(valid.mean(axis=1)>=.80):
        u=h[valid[i]]
        if np.linalg.matrix_rank(u)==u.shape[1]:
            result[i]=np.linalg.lstsq(u,values[i,valid[i]],rcond=None)[0]
    return result


def features(tag,train):
    """A centered log intensity per species, with no zero replacement."""
    pos=tag.gt(0)
    support=pos.loc[train&tag.notna().any(axis=1)].mean()
    cols=sorted([k for k in tag if k not in PRIOR and support[k]>=.80])
    h=design(cols)
    v=tag[cols].where(pos[cols])
    log=np.log(v)
    centered=(log-log.loc[train].mean()).to_numpy(float)
    ranks=norm(tag[cols],train,True).to_numpy(float)
    blocks=[regress(x,h) for x in [centered,ranks]]
    f=pd.DataFrame(np.column_stack(blocks),index=tag.index,
                   columns=[s+"_"+k for s in SCALES for k in AXES])
    f["positive"]=v.notna().mean(axis=1)
    f["coverage"]=tag[cols].notna().mean(axis=1)
    return f,cols


def prepare():
    d=s.joined()
    tag=targets(d)
    day=anchor.single_draw(d)
    ordered=fc.eligible(d)&anchor.before(d,day,"stool")
    ref=ordered&d.role.eq("discovery")
    data,cols=features(tag,ref)
    t=d.loc[ordered&d.role.isin(s.EVAL)].join(data)
    t=t.dropna(subset=[*data.columns,*s.COV,"gut_fiber"])
    t=t.assign(serum=day.loc[t.index])
    check(not set(t[FAM])&set(d.loc[ref,FAM]),"training overlap")
    timing=t.copy()
    timing["first"]=t[["first","serum"]].min(axis=1)
    lab,fields=read_clinical(t,"blood")
    blood=fc.daily(lab,["tg","hdl","ldl"])
    for k in ("tg","hdl","ldl"):
        u=aggregate(timing,blood,k)
        t["hist_"+k]=u.pre.where(u.pre_day<timing["first"])
    return t,cols


def analyze(t,history):
    g,fam=pd.factorize(t[FAM])
    meta=dict(n=len(t),nf=len(fam))
    if len(fam)<100:
        return meta
    c=confounders(t,np.ones(len(t),bool))
    base=np.column_stack([c,t.role.eq("outside"),t.positive,t.coverage,
                           (t.gut_date-t.serum).dt.days/30])
    body=clipped(t[s.BODY].to_numpy(float))
    controls=dict(common=base,size=np.column_stack([base,body]),
                  full=np.column_stack([base,s.extra(t,"fiber")]))
    if history:
        extra=clipped(t[["hist_tg","hist_hdl","hist_ldl"]].to_numpy(float))
        controls={key:np.column_stack([c,extra]) for key,c in controls.items()}
    cols=[a+"_"+b for a in SCALES for b in AXES]
    z=zscore(clipped(t[["fiber","gut_fiber",*cols]].to_numpy(float)))
    x,m=z[:,:2].T
    tests={}
    for label,c in controls.items():
        raw=many(orthogonal(c),x,m,z[:,2:],g)
        tests[label]={}
        for i,k in enumerate(cols):
            v={a:float(raw[a][i]) for a in ("b","ab","sab","joint","total","direct")}
            v["a"]=float(raw["a"])
            tests[label][k]=v
    return dict(**meta,tests=tests,before=int(t.serum.lt(t["first"]).sum()),
                median_days=float((t.gut_date-t.serum).dt.days.median()))


def summarize(t):
    hist=t[["hist_tg","hist_hdl","hist_ldl"]].notna().all(1)
    runs={}
    for label,valid in [("stool",t.serum.notna()),("diary",t.serum<t["first"]),
                        ("history_control",hist),("history",hist)]:
        runs[label]={role:analyze(t.loc[valid&(t.role.eq(role) if role!="pooled" else True)],
                                 label=="history") for role in ROLES}
    # Require both metrics and both evaluation panels to agree. The pooled
    # analysis is summarized separately and also charged to the denominator.
    records=[]
    for name,r in runs.items():
        for kind,parts in [("pooled",["pooled"]),("both",list(s.EVAL))]:
            if not all("tests" in r[role] for role in parts):
                continue
            for key in MODELS:
                for axis in AXES:
                    v=[r[role]["tests"][key][k+"_"+axis] for role in parts for k in SCALES]
                    effect=[u["ab"] for u in v]
                    same=min(effect)>0 or max(effect)<0
                    p=max(i["joint"] for i in v) if same else 1.
                    records.append(dict(window=name,panel=kind,model=key,axis=axis,ab=effect,p=p))
    size=len(runs)*len(MODELS)*len(AXES)*2
    for v,h in zip(records,adjusted([r["p"] for r in records],size=size),strict=True):
        v["holm"]=float(h)
    return dict(runs=runs,contrasts=records,size=size)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=s.SAVETO/"checks.json"
    check(s.get(parent)["code"]==s.check_dirs(),"sweep")
    t,cols=prepare()
    stats=summarize(t)
    print("SPECIES",len(cols),"tests",stats["size"])
    for name,v in stats["runs"].items():
        print(name,[v[k]["n"] for k in ROLES])
    for x in stats["contrasts"]:
        if x["holm"]<.05 or x["window"]=="stool" and x["panel"]=="both":
            print(x["window"],x["panel"],x["model"],x["axis"],
                  " ".join("%+.4f"%y for y in x["ab"]),"H%.6g"%x["holm"])
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),species=cols,**stats))
    print("TAG VERIFIED",sha(dest))


if __name__=="__main__":
    main()
