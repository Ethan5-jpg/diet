"""Separate nutritional covariates while respecting the original five-block structure.

For each of 4! internal nutritional orders and 5! outer orders, average the
increment from adding a variable. All path calculations use the same people.
Re-run with python -B profiles/nested.py in a completed private workspace.
"""
import math
import os
import itertools
from pathlib import Path
import attenuation as a
import lipid_sets as lip
import sweep as s
import pandas as pd
import numpy as np
from inventory import WORK, FAM, sha, write, check
from paths import grouped, zscore, clipped, orthogonal
from scores import confounders

OUT = WORK/"upf_nested"
NAMES = ("fiber","carb","protein","sodium")
OTHER = ("body","logging","behaviour","medication")
OUTCOMES = ("all","minus_tag")
PAIRS = tuple(itertools.combinations(range(4),2))


def weight(i, size):
    return 1./size/math.comb(size-1,i.bit_count())


def nested(table):
    """Dimensions are non-nutritional subset, nutritional subset, then arbitrary axes."""
    outer,inner=table.shape[:2]
    n,m=outer.bit_length()-1,inner.bit_length()-1
    check(outer==2**n and inner==2**m,"incomplete combinations")
    nutrients = sum(weight(i,n+1)*a.marginal(table[i],m) for i in range(outer))
    full = np.concatenate([table[:,0],table[:,-1]],axis=0)
    blocks=a.marginal(full,n+1)
    check(np.allclose(nutrients.sum(0),blocks[-1],atol=1.e-9),"group contribution")
    check(np.allclose(blocks.sum(0),table[0,0]-table[-1,-1]),"all additions")
    return nutrients,blocks


def contrasts(t):
    names,blocks=nested(t)
    estimates=dict(zip(NAMES,names,strict=True))
    for j,key in enumerate(OTHER):
        estimates["nutrition_vs_"+key]=blocks[-1]-blocks[j]
    for i,j in PAIRS:
        estimates[NAMES[i]+"_vs_"+NAMES[j]]=names[i]-names[j]
    for j,key in enumerate(NAMES):
        estimates["only_"+key]=t[0,1<<j]
        estimates["last_"+key]=t[-1,15^(1<<j)]-t[-1,-1]
    return estimates,blocks[-1]


def project(c,blocks,v):
    check([k for k in s.NUTRIENTS if k not in [a.X,"events"]]==list(NAMES),"nutrient order")
    other=[blocks[j] for j in [0,2,3,4]]
    nutrition=[blocks[1][:,j:j+1] for j in range(4)]
    # Use one dot product derivative per row for the standardized product.
    shape=(16,16)
    point=np.empty((*shape,v.shape[1]-2))
    deriv=np.empty((*shape,len(v),v.shape[1]-2))
    for i,j in itertools.product(range(16),repeat=2):
        cols=[c]+[z for k,z in enumerate(other) if i&(1<<k)]+[z for k,z in enumerate(nutrition) if j&(1<<k)]
        p,u=a.associations(orthogonal(np.column_stack(cols)),v)
        point[i,j],deriv[i,j]=p[2],u[2]
    pt,part=contrasts(point)
    fn,_=contrasts(deriv)
    return pt,fn,part,point


def analyse(d,raw,fit,ref,seed):
    recipe,b=fit
    mat,frac,keep=lip.panel(d,raw,recipe)
    use=keep&s.common_rows(d)
    t=d.loc[use]
    group,units=pd.factorize(t[FAM])
    check(len(units)>=100,"support")
    c=np.column_stack([confounders(t,np.ones(len(t),bool)),frac[use]])
    ys=mat[use]@b[:,[lip.VARIANTS.index(k) for k in OUTCOMES]]
    blocks=a.build_blocks(t)
    estimates={}
    infl=[]
    for method in s.METHOD:
        v=zscore(clipped(np.column_stack([t[a.X],t[a.X+"_"+method],ys])))
        pt,fn,part,levels=project(c,blocks,v)
        for j,label in enumerate(OUTCOMES):
            orig=ref["estimates"][method+"_"+label]
            for k,value in [("base",levels[0,0,j]),("full",levels[-1,-1,j]),("nutrition",part[j])]:
                check(abs(orig[k]["value"]-value)<1.e-9,"original value "+k)
        for k in pt:
            for j,label in enumerate(OUTCOMES):
                estimates[(method,label,k)]=float(pt[k][j])
                infl.append(fn[k][:,j])
    n=len(units)
    u=grouped(np.column_stack(infl),group,n)*np.sqrt(n/(n-1))
    se,crit=a.intervals(u,seed)
    out={}
    for (key,label,k),value,sd in zip(estimates.keys(),estimates.values(),se,strict=True):
        bounds=[float(value-crit*sd),float(value+crit*sd)]
        out.setdefault(key+"_"+label,{})[k]=dict(value=value,se=float(sd),simultaneous=bounds)
    return dict(results=out,critical=crit,comparisons=len(se),n=len(t),families=n)


def main():
    os.umask(0o077)
    check(not OUT.exists(),"use a new workspace")
    source=a.DEST/"estimates.json"
    old=s.get(source)
    check(old["source"]==sha(Path(a.__file__)) and old["parent"]==sha(lip.TARGET/"checks.json"),"parent version")
    tr,y,d,yy=lip.data_load()
    fits,_=lip.train_profiles(tr,y)
    data={}
    for i,role in enumerate(s.EVAL):
        mask=d.role.eq(role)
        r=analyse(d.loc[mask],yy.loc[mask],fits[a.X],old["results"][role],20261291+i)
        data[role]=r
        print(role,r["n"],r["families"],r["comparisons"],r["critical"])
        for key,u in r["results"].items():
            for label,which in [("contributions",NAMES),("contrasts",[k for k in u if "_vs_" in k])]:
                print(key,label," ".join("%s%+.5f%s"%(k,u[k]["value"],
                      "*" if np.prod(u[k]["simultaneous"])>0 else "") for k in which),flush=True)
    OUT.mkdir(mode=0o700)
    p=OUT/"estimates.json"
    write(p,dict(source=sha(Path(__file__)),parent=sha(source),results=data))
    print("NESTED CHECKED",sha(p))


if __name__ == "__main__":
    main()
