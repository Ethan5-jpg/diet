"""Does questionnaire-change x triad predict diary-change x triad out of family?

Compute separately residualized interaction columns using training-only
projection and training centers. This is a concordance diagnostic. As a
separate task predict the diary column with questionnaire inputs alone,
first omitting and then including the questionnaire interaction. Use
leave-one-family-out (LOFO) and common folds for both targets. The score
for a held-out family never receives that family's diary inputs.
"""
import study_io as io
import panels as pa
import trajectory as tj
import after_stool as a
import serum_cohort as co
import product_agreement as pg
import numpy as np
import pandas as pd
from inventory import FAM,check
from scipy.stats import rankdata

SEED=732240
DRAWS=9999


def fit(v,y,train,ridge):
    mean=v[train].mean(0)
    scale=v[train].std(0)
    z=(v-mean)/np.where(scale>1.e-9,scale,1.)
    mu=y[train].mean()
    lhs=z[train].T@z[train]+np.eye(v.shape[1])*train.sum()*ridge
    beta=np.linalg.pinv(lhs,rcond=1.e-10)@z[train].T@(y[train]-mu)
    return mu+z@beta


def transform(w,train,clip):
    if clip:
        w=np.clip(w,*np.quantile(w[train],[.05,.95],axis=0))
    return w-w[train].mean(0)


def run(c,pair,g,clip=False,ridge=0.):
    result=np.empty((len(g),8))
    for fam in np.unique(g):
        sel=g==fam
        train=~sel
        x,y,m,n,h=transform(pair,train,clip).T
        q=np.c_[c,x,m,h,m*h]
        d=np.c_[c,y,n,h,n*h]
        left=x*h-fit(q,x*h,train,ridge)
        right=y*h-fit(d,y*h,train,ridge)
        # Held-out diary y and n enter right only as reference measurements.
        # Predictions for y and y*h use only the common questionnaire model.
        preds=np.c_[fit(q,y*h,train,ridge),fit(np.c_[q,x*h],y*h,train,ridge),
                    fit(q,y,train,ridge),fit(np.c_[q,x*h],y,train,ridge)]
        result[sel]=np.c_[left,right,y*h,preds,y][sel]
    return result


def summarize(w,g):
    x=w[:,0]
    y=w[:,1]
    q=pg.diagnose(x,y,g)
    q["spearman"]=float(pg.corr(rankdata(x),rankdata(y)))
    for name,label,base,added in (("product",w[:,2],w[:,3],w[:,4]),
                                   ("change",w[:,7],w[:,5],w[:,6])):
        sq=np.column_stack([(label-base)**2,(label-added)**2])
        agg=np.zeros((int(g.max())+1,2))
        np.add.at(agg,g,sq)
        rng=np.random.default_rng(SEED)
        weight=rng.multinomial(len(agg),np.ones(len(agg))/len(agg),size=DRAWS)
        denom,after=(weight@agg).T
        gain=float(100*(1-agg[:,1].sum()/agg[:,0].sum()))
        q[name]=dict(error_reduction=gain,ci=np.quantile(100*(1-after/denom),[.025,.975]).tolist(),
                     positive=int((agg[:,0]>agg[:,1]).sum()))
    return q


def main():
    io.preflight()
    io.result("product_agreement")
    t,_,_,_=tj.roster()
    d=a.ex.diary(t,co.FIRST)
    valid=d["last"].lt(t.gut_date)&t.fiber2.notna()
    v=t.loc[valid]
    u=d.loc[valid]
    g,ids=pd.factorize(v[FAM])
    pair=np.c_[v.x2-v.x1,v.fiber2-u.fiber,(v.x1+v.x2)/2,(v.fiber2+u.fiber)/2,v.three].astype(float)
    c=np.c_[pa.sf.covariates(v),(v.y1-v.q2).dt.days/30]
    check(np.isfinite(pair).all(),"complete two-wave panel")
    rows={}
    for name,design in (("time",c),("small",c[:,:4])):
        for clip in (False,True):
            for ridge in (0.,.1):
                y=run(design,pair,g,clip,ridge)
                r=summarize(y,g)
                label=".".join(map(str,(name,int(clip),ridge)))
                rows[label]=r
                print(label,*[round(q,5) for q in (r["r"],*r["ci"],r["spearman"],
                      r["product"]["error_reduction"],*r["product"]["ci"],r["change"]["error_reduction"])])
    io.save(__file__,dict(n=len(g),nf=len(ids),seed=SEED,draws=DRAWS,rows=rows),
            ["panels.py","interaction_stats.py","dxa_timing.py","trajectory.py","after_stool.py",
             "product_agreement.py","schedule_check.py"],["product_agreement"])


if __name__=="__main__":
    main()
