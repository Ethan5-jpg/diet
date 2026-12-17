"""Cross-check weekly reports against observed source-specific diary fiber.

Use only the reported baseline diet as a predictor. Training families are
separate from the longitudinal diary and serum panels. In particular the
stool and the later serum panel are never used to predict food.
"""
import gbase as g
import gcohort as h
import gcereal as d
import glabels as l
import gsplit as s
import gserum as a
import numpy as np
import pandas as pd
from gbase import p,check,PID
from scipy.stats import spearmanr

MATCH={"bread":("allbread","bread","wholebread","rye","flat","roll","other_bread","veg"),
       "white":("bread","wholebread","roll","flat","other_bread"),
       "brown":("bread","wholebread","rye"),"whole":("wholebread","bread","whole_or_rye","whole_minus_bread"),
       "other":("bread","wholebread","other_bread"),"cereal":("cereal","breakfast","oats","granola","cereal_other"),
       "flakes":("corn_flakes","bran_label","fiber_label","remaining_cereal","cereal_other","oats","granola"),
       "oatmeal":("oats","cereal","side","granola","oats_granola"),
       "granola":("granola","oats","cereal","cereal_other")}

SOURCES=("allbread","wholebread","bread","whole_minus_bread","whole_or_rye","allgrain",
         "grain_minus_veg","nonpotato_minus_veg","cereal","oats","granola","cereal_other",
         "breakfast","oats_granola","corn_flakes","flat","roll","rye","pasta")


def measures(t,days,ev):
    x=h.survey_sources(t,days,ev)
    a0=s.matrix(t,days,ev,d.NAMES,d.split(ev))[0]
    for key in d.EXTRA:
        x[key]=a0[:,d.NAMES.index(key)+1]
    check(np.allclose(x[list(d.EXTRA)].sum(1),x.cereal_other),"flake descriptors")
    return x


def donor():
    pair,*_=s.two_visits()
    t,days,gid,c=h.other_families(pair)
    q=p.co.survey(t)
    first=days.groupby(PID).date.min().reindex(t.index)
    before=q.question.lt(first)&(t.gut_date-q.question).dt.days.between(1,365)
    ok=(before&~q.repeat_form&(q.nfood>=p.co.MIN_FOODS)).to_numpy(bool)
    v=t.loc[ok]
    u=days.loc[days[PID].isin(v.index)]
    ev=h.load(v,u)
    x=measures(v,u,ev)
    check(q.loc[ok].question.lt(first.loc[ok]).all() and (first.loc[ok]<v.gut_date).all(),"food order")
    return v,q.loc[ok],p.groups(gid[ok]),c[ok],x


def cohort_late(v):
    t=v["t"]
    days=g.rec.da.daily(t)
    diary=g.rec.summaries(t,days)
    ok=diary.days.ge(3).to_numpy()
    y=t.loc[ok]
    u=days.loc[days[PID].isin(y.index)&days.research_stage.eq(p.co.AWAY)]
    ev=h.load(y,u)
    timing=dict(n=len(y),after=g.count(diary.start.gt(t.y1)),before=g.count(diary.end.lt(t.y1)),
                gap=float((diary.start-t.y1).dt.days.median()),pre_stool=g.count(diary.end.lt(t.gut2_date)))
    return y,measures(y,u,ev),timing


def calc(c,z,y,h):
    b,u,*_=p.st.fit(c,z[:,None],y,h)
    return p.st.interval(b[0],u[:,0])


def agreement(q,h,c,obs):
    rows={}
    x=a.reports(q)
    for key,targets in MATCH.items():
        ok=x[key].notna().to_numpy()
        w=x.loc[ok,key].to_numpy(float)
        if not a.eligible(w,key in a.CHOICES):
            continue
        z=a.exposure(w,key in a.CHOICES)
        for col in targets:
            y=obs.loc[ok,col].to_numpy(float)
            if np.count_nonzero(y)<10 or y.std()<1.e-9:
                continue
            r=calc(c[ok],z,y,p.groups(h[ok]))
            r.update(n=len(z),support=g.count(y!=0),rho=float(spearmanr(z,y)[0]),r=float(np.corrcoef(z,y)[0,1]))
            if key in a.CHOICES:
                r.update(yes=float(y[w>0].mean()),no=float(y[w==0].mean()))
            rows[key+"."+col]=r
    a.correct(list(rows.values()),sum(map(len,MATCH.values())))
    return rows


def features(q):
    u=p.ex.predictors(q)
    for k in ("bread","cereal"):
        for i in p.ex.CODES[k]:
            u[k+"_"+str(i)]=u[k]*u[k+str(i)]
    return u.to_numpy(float)


def predict(src,resp,dest):
    # Raw outcome on the diary scale. Training-only imputation, clipping,
    # centering and ridge penalty fixed independently of the two bacteria.
    median=np.nanmedian(src,axis=0)
    check(np.isfinite(median).all(),"predictors")
    z=np.where(np.isfinite(src),src,median)
    x=np.where(np.isfinite(dest),dest,median)
    lo,hi=np.quantile(z,[.01,.99],axis=0)
    hi=np.where(lo==hi,np.max(z,axis=0),hi)
    z,x=np.clip(z,lo,hi),np.clip(x,lo,hi)
    mu,sd=z.mean(0),np.maximum(z.std(0),1.e-8)
    z,x=(z-mu)/sd,(x-mu)/sd
    mean=resp.mean(0)
    w=np.linalg.solve(z.T@z+.10*len(z)*np.eye(z.shape[1]),z.T@(resp-mean))
    return x@w+mean


def cross(q,h,y):
    features0=features(q)
    fold=np.random.default_rng(99177).permutation(h.max()+1)[h]%5
    pred=np.zeros_like(y)
    ref=np.zeros_like(y)
    for j in range(5):
        tr=fold!=j
        pred[~tr]=predict(features0[tr],y[tr],features0[~tr])
        ref[~tr]=y[tr].mean(0)
    return pred,ref
