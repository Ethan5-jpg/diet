"""Separate nonlinear effect modification from curved main effects.

Continuous restricted cubic splines with fixed quantile knots and all
lower-order terms. Test the whole interaction and the departure from
a single product separately. Also test six composition axes as a block.
A restricted family-score sign test complements cluster-robust Wald tests.
Assays selected from the earlier scans are flagged as follow-up checks.
"""
import study_io as io
import panels as pa
import interaction_stats as st
import locked_cv as cv
import class_shift as cs
import lysope_detail as ld
import diary_tg as tg
import dxa_regions as reg
import numpy as np
import pandas as pd
from inventory import FAM,check
from paths import orthogonal,grouped,zscore

DRAWS=9999
SEED=167341


def basis(x):
    # Three knots give one linear and one nonlinear component with linear tails.
    a,b,c=np.quantile(x,[.1,.5,.9])
    check(a<b<c,"distinct knots")
    cube=lambda k:np.maximum(x-k,0.)**3
    h=(cube(a)-(c-a)/(c-b)*cube(b)+(b-a)/(c-b)*cube(c))/(c-a)**2
    q=orthogonal(np.c_[np.ones(len(x)),x])
    return np.c_[x,zscore(h-q@(q.T@h))]


def tensor(x,z):
    return (x[:,:,None]*z[:,None,:]).reshape(len(x),-1)


def joint(c,block,y,g,rng):
    b,u,*_=st.fit(c,block,y,g)
    test=st.wald(b,u)
    q=orthogonal(c)
    r=block-q@(q.T@block)
    v=y-q@(q.T@y)
    scores=grouped(r*v[:,None],g,int(g.max())+1)
    left,s,_=np.linalg.svd(scores,full_matrices=False)
    check(s[-1]>s[0]*1.e-10,"score rank")
    value=np.square(left.sum(0)).sum()
    hit=1
    for i in range(0,DRAWS,500):
        signs=2.*rng.integers(0,2,size=(min(500,DRAWS-i),len(left)),dtype=np.int8)-1.
        hit+=int((np.square(signs@left).sum(1)>=value-1.e-11).sum())
    test.update(score_p=hit/(DRAWS+1),n=len(g),nf=len(left))
    return test


def estimate(c,x,m,y,g,rng,history=None):
    u,v=basis(x),basis(m)
    mat=tensor(u,v)
    nuisance=np.c_[c,u,v]
    if history is not None:
        mod=history[:,None]
        nuisance=np.c_[nuisance,mod,u*mod,v*mod,mat]
        mat=mat*mod
    return {"joint":joint(nuisance,mat,y,g,rng),
            "extra":joint(np.c_[nuisance,mat[:,0]],mat[:,1:],y,g,rng)}


def profiles():
    a,t,(_,waves,_,parts),ab=pa.serum()
    yield "serum",a.raw,a.series("basic"),a.groups,ab,None,None
    def phases(v,s,change_only=False):
        y=(v-v.mean(0))/v[:,1].std(ddof=1)
        c=a.controls["full"][s]
        r=dict(change=(c,y[:,1]-y[:,0]))
        if not change_only:
            r.update(follow=(c,y[:,1]),conditioned=(np.c_[c,y[:,0]],y[:,1]))
        return r
    val=np.column_stack([v.loc[t.index,ld.FIELD].to_numpy(float) for v in waves])
    sel=np.isfinite(val).all(1)
    pair=np.clip(val[sel],*np.quantile(val[sel],[.01,.99]))
    yield "lysope",a.raw[sel],phases(pair,sel),pd.factorize(a.groups[sel])[0],None,3,None
    pe=cs.panels(t,waves,parts[-2][("lipid","fiber")])[0]["pe"]
    good,d=cs.restrict(t)
    mask=good&np.isfinite(pe).all(1)
    yield "pe_history",a.raw[mask],phases(pe[mask],mask,True),pd.factorize(a.groups[mask])[0],None,3,d[mask]
    d,cal,_,_,mat,_=pa.f.input_data()
    for ref in ("","stool","diary"):
        b,v,*_=pa.dxa(d,cal,ref)
        sub=mat[d.index.get_indexer(v.index)]
        yield "dxa_"+b.label,b.raw,b.series("full"),b.groups,sub,None,None
        if ref:
            y=reg.raw(v,cal,"ag",ref)
            y=np.clip(y,*np.quantile(y,[.01,.99]))
            y=(y-y.mean(0))/y[:,1].std(ddof=1)
            c=b.controls["full"]
            defs=dict(change=(c,y[:,1]-y[:,0]),conditioned=(np.c_[c,y[:,0]],y[:,1]))
            yield "regional_"+ref,b.raw,defs,b.groups,None,2,None
    z=cal["tg"]
    keep=tg.eligible(d,z,"stool",True)
    v=d.loc[keep]
    w=z.loc[keep]
    c=pa.p.terms(v,w,"stool")[2]
    y=pa.f.measures(w,"tg","stool")
    raw=v[["fiber","m_fwd","gut_shannon","panel3"]].to_numpy(float)
    yield "tg",raw,dict(follow=(c,y[:,1]),change=(c,y[:,1]-y[:,0]),
                          conditioned=(np.c_[c,y[:,0]],y[:,1])),pd.factorize(v[FAM])[0],None,2,None


def main():
    io.preflight()
    for k in ("primary","class_shift","lysope_detail","dxa_regions","diary_tg"):
        io.result(k)
    rng=np.random.default_rng(SEED)
    rows={}
    for label,raw,targets,g,ab,chosen,history in profiles():
        x,*mods=io.dosage(raw).T
        if ab is not None:
            pcs=cv.pcs(ab,np.ones(len(g),bool),6)
        for stage,(cov,y) in targets.items():
            stem=label+"."+stage+"."
            for j,(key,z) in enumerate(zip(io.MARKERS,mods),1):
                if chosen is None or chosen==j:
                    r=estimate(cov,x,z,y,g,rng,history)
                    rows.update({stem+key+"."+k:q for k,q in r.items()})
            if ab is not None:
                rows[stem+"community"]=joint(np.c_[cov,basis(x),pcs],x[:,None]*pcs,y,g,rng)
        print("PANEL",label,len(g),flush=True)
    tests=list(rows.values())
    hits=int(st.correct(tests,"holm"))
    controls=[dict(p=r["score_p"]) for r in tests]
    signs=int(st.correct(controls,"holm"))
    for k,q in zip(rows,controls):
        rows[k]["score_holm"]=q["holm"]
    print("TESTS",len(rows),hits,signs)
    for k,r in sorted(rows.items(),key=lambda item:item[1]["score_p"]):
        if min(r["p"],r["score_p"])<.04 or k.endswith("follow.community"):
            print(k,r["df"],*[round(r[j],6) for j in ("p","holm","score_p","score_holm")])
    io.save(__file__,dict(seed=SEED,draws=DRAWS,rows=rows,hits=hits,signs=signs),
            ["panels.py","interaction_stats.py","lysope_detail.py","dxa_regions.py","locked_cv.py",
             "dxa_timing.py","class_shift.py","diary_tg.py","lysope_specificity.py","history_panel.py",
             "multi_score.py"],["primary","class_shift","lysope_detail","dxa_regions","diary_tg"])


if __name__=="__main__":
    main()
