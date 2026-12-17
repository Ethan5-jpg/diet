"""Molecular coherence and PE specificity of the dietary history interaction.

Assess all five measured phosphatidylethanolamines and omit them in turn.
Use exactly matched molecules at each visit. The contrast against other
lipids is a difference of standardized abundances, not a molar fraction.
"""
import pe_core as p
import pe_sizes as sz
import pe_stats as st
from inventory import check
import numpy as np
import pandas as pd


def panels(r):
    names,limits,*_=r.recipe
    raw=[w.loc[r.t.index,names].to_numpy(float) for w in r.waves]
    paired=np.isfinite(raw[0])&np.isfinite(raw[1])
    a=np.stack([p.io.s.scale_apply(x,limits)[0] for x in raw],axis=1)
    pe=np.isin(names,r.names)
    base=p.cs.averages(a,paired,pe)
    other=p.cs.averages(a,paired,~pe)
    check(pe.sum()==5 and np.allclose(base,r.pairs["pe"][r.sel]),"matched PE")
    out=dict(PE=base,others=other,relative=base-other)
    label=np.array([p.lipid_sets.species(v) for v in names])
    for k in ("pc","lysope","tag"):
        mask=label==k
        if mask.sum()>=4:
            u=p.cs.averages(a,paired,mask)
            out[k]=u
            out["versus_"+k]=base-u
    complete=paired[:,pe].all(1)
    out["complete"]=np.where(complete[:,None],base,np.nan)
    for j in np.flatnonzero(pe):
        key=names[j].split(":",1)[1]
        sel=pe.copy()
        sel[j]=False
        out["omit_"+key]=p.cs.averages(a,paired,sel)
        out[key]=np.where(paired[:,j,None],a[:,:,j],np.nan)
    return out


def analyze(r,diets,sets):
    rows={}
    tests=[]
    scores=[]
    for food,(w,points) in diets.items():
        meta,x,z,d,_,g,c=sz.prepare(r,food,w,points,"triad")
        idx=np.isfinite(w)
        for name,pair in sets.items():
            use=np.isfinite(pair[idx]).all(1)
            if min(d[use].sum(),len(d[use])-d[use].sum())<15 or use.sum()<55:
                continue
            y=p.scaled(pair[idx][use])
            dd=d[use]
            codes,fam=pd.factorize(r.g[idx][use])
            for clock in ("change","conditioned"):
                cv=p.precov(c[use],dd,y,clock)
                out,u,s=st.single(cv,x[use],dd,z[use],p.series(y)[clock],codes)
                row=out["gap"]
                row.update(n=len(codes),nf=len(fam))
                score=np.zeros(r.nf)
                score[fam]=s
                tests.append(row)
                scores.append(score)
                rows[".".join((food,clock,name))]=row
    st.signs(tests,scores)
    return rows


def main():
    p.prepare()
    ref=p.result("pe_sizes")
    r=p.cohort()
    diets=sz.diets(r)
    grid=panels(r)
    rows=analyze(r,diets,grid)
    print("SCOPE",len(rows),len(grid))
    for key,v in rows.items():
        food,k,name=key.split(".",2)
        if name=="PE":
            check(np.isclose(v["beta"],ref[food+".triad"][k]["gap"]["beta"]),"parent estimate")
        print(key,v["n"],p.nums(v["beta"],*v["ci"],v["p"],v["sign"],v["maxp"],v["holm"]))
    p.write(__file__,dict(rows=rows,seed=st.SEED,draws=st.DRAWS),["pe_sizes"])


if __name__=="__main__":
    main()
