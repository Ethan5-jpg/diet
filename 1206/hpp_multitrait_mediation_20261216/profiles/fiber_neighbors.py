"""Diagnostic of odd-total-carbon TAGs with directly matched neighbors.

Freeze species eligibility from the TAG analysis. For C:U compare intensity
to the geometric mean of (C-1):U and (C+1):U, all measured in the same
sample. Also reverse the parity of the center. Require a participant to
have positive values for at least 80% of triples. Keep complete triples and
a zero-retaining rank transform as sensitivities. No molecular identities
beyond the reported sum compositions are inferred. Serum precedes stool.
    python -B profiles/fiber_neighbors.py
"""
import os
from pathlib import Path
import sweep as s
import fiber_tags as ft
from inventory import WORK,FAM,check,sha,write
from paths import clipped,zscore,adjusted,orthogonal,many
from scores import confounders
import numpy as np
import pandas as pd

OUT=WORK/"fiber_neighbors"
ORIENT=("odd","even")
SAMPLES=("eligible","complete","earliest","history","adjusted")
METHODS=("common","size","full")


def triples(cols,odd):
    keys=sorted(tuple(map(int,x.split(":"))) for x in cols)
    check(not set(cols)&ft.PRIOR and len(keys)==len(set(keys)),"assay list")
    return [[str(c+j)+":"+str(u) for j in (-1,0,1)] for c,u in keys
            if c%2==int(odd) and all((c+j,u) in keys for j in (-1,1))]


def contrasts(raw,ref,cols,trip):
    ranked=ft.norm(raw[cols],ref,True)
    log=np.log(raw[cols].where(raw[cols]>0))
    centered=log-log.loc[ref].mean()
    out=[]
    for v in [centered,ranked]:
        values=[]
        for a,c,b in trip:
            values.append(v[c]-.5*(v[a]+v[b]))
        out.append(np.column_stack(values))
    return np.stack(out,axis=2)


def average(values,threshold=.8):
    good=np.isfinite(values)
    frac=good.mean(axis=1)
    y=np.nansum(values,axis=1)/np.maximum(good.sum(axis=1),1)
    y[frac<threshold]=np.nan
    return y,frac


def run(t,y,frac,history=False):
    g,fam=pd.factorize(t[FAM])
    stats=dict(n=len(t),nf=len(fam))
    if len(fam)<100:
        return stats
    c=np.column_stack([confounders(t,np.ones(len(t),bool)),t.role.eq("outside"),
                       (t.gut_date-t.serum).dt.days/30,frac,t.positive,t.coverage])
    if history:
        c=np.column_stack([c,clipped(t[["hist_tg","hist_hdl","hist_ldl"]].to_numpy(float))])
    models=(c,np.column_stack([c,clipped(t[s.BODY].to_numpy(float))]),
              np.column_stack([c,s.extra(t,"fiber")]))
    x,m=zscore(clipped(t[["fiber","gut_fiber"]].to_numpy(float))).T
    effects={}
    for model,design in zip(METHODS,models,strict=True):
        v=many(orthogonal(design),x,m,zscore(clipped(y)),g)
        effects[model]=[dict(ab=float(a),se=float(b),p=float(p)) for a,b,p in
                        zip(v["ab"],v["sab"],v["joint"],strict=True)]
    return dict(**stats,effects=effects)


def analyze(t,mat,trip):
    y,frac=average(mat)
    ok=np.isfinite(y).all(axis=1)
    history=t[["hist_tg","hist_hdl","hist_ldl"]].notna().all(1).to_numpy()
    conditions=dict(eligible=ok,complete=(frac==1).all(axis=1),earliest=ok&(t.serum<t["first"]).to_numpy(),
                    history=ok&history,adjusted=ok&history)
    rows={}
    for name,take in conditions.items():
        rows[name]={}
        for k in ft.ROLES:
            sel=take if k=="pooled" else take&t.role.eq(k).to_numpy()
            rows[name][k]=run(t.loc[sel],y[sel],frac[sel],name=="adjusted")
    # Diagnostic leave-one-center and leave-one-carbon-number checks.
    # Hold support fixed by using only people with all triples available.
    centers=[k[1] for k in trip]
    subsets={k:[s!=k for s in centers] for k in centers}
    for c in sorted({s.split(":")[0] for s in centers}):
        subsets[c]=[s.split(":")[0]!=c for s in centers]
    keep=conditions["complete"]
    sensitivity={}
    for k,mask in subsets.items():
        if not any(mask):
            continue
        a,b=average(mat[keep][:,mask])
        sensitivity[k]=run(t.loc[keep],a,b)
    return dict(triples=trip,panels=rows,drop=sensitivity)


def collect(data):
    contrasts=[]
    for center,m in data.items():
        for sample,row in m["panels"].items():
            for pop,groups in [("both",s.EVAL),("pooled",("pooled",))]:
                if not all("effects" in row[k] for k in groups):
                    continue
                for model in METHODS:
                    u=[v for k in groups for v in row[k]["effects"][model]]
                    estimates=[v["ab"] for v in u]
                    same=min(estimates)>0 or max(estimates)<0
                    contrasts.append(dict(center=center,sample=sample,group=pop,model=model,
                                          values=estimates,p=max(i["p"] for i in u) if same else 1.))
    count=len(ORIENT)*len(SAMPLES)*2*len(METHODS)
    for v,h in zip(contrasts,adjusted([r["p"] for r in contrasts],size=count),strict=True):
        v["holm"]=float(h)
    return count,contrasts


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    s.check_dirs()
    parent=ft.OUT/"estimates.json"
    rec=s.get(parent)
    check(rec["code"]==sha(Path(ft.__file__)),"TAG version")
    t,cols=ft.prepare()
    check(rec["species"]==cols,"TAG species")
    d=s.joined()
    tags=ft.targets(d)
    ref=d.role.eq("discovery")&ft.fc.eligible(d)&ft.anchor.before(d,ft.anchor.single_draw(d),"stool")
    ix=d.index.get_indexer(t.index)
    check((ix>=0).all() and not ref.iloc[ix].any(),"reference sample")
    data={}
    for group in ORIENT:
        tri=triples(cols,group=="odd")
        check(len(tri)>=3,"too few neighboring triplets")
        v=contrasts(tags,ref,cols,tri)[ix]
        data[group]=analyze(t,v,tri)
        print(group,len(tri),[data[group]["panels"][k]["pooled"]["n"] for k in SAMPLES])
        for label,u in data[group]["drop"].items():
            if "effects" in u:
                print("DROP",group,label,*[round(y["ab"],4) for y in u["effects"]["common"]])
    total,stats=collect(data)
    for row in stats:
        if row["holm"]<.05 or row["sample"]=="eligible":
            print(row["center"],row["sample"],row["group"],row["model"],
                  " ".join("%+.4f"%k for k in row["values"]),"H%.4g"%row["holm"])
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),raw=data,planned=total,tests=stats))
    print("NEIGHBORS VERIFIED",sha(dest))


if __name__=="__main__":
    main()
