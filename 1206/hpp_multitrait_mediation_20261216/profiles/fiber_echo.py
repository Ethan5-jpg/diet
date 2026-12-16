"""Check ultrasound selection, technical variation and baseline imprecision.

Native speed of sound is not a clinical diagnosis. Probe the selected two-stool
subset against all paired exams, and the subset whose first scan predates the
diary against the other paired exams. Include the original operational filter.
The optional variance subtraction assumes independent within-exam errors with
no common bias. It cannot remove systematic scan effects. All estimates are
exploratory and condition on the training data.
    python -B profiles/fiber_echo.py
"""
from pathlib import Path
import os
import sweep as s
import fiber_lag as lag
import fiber_forward as f
import numpy as np
import pandas as pd
from scipy.stats import norm
from inventory import FAM, WORK, check, sha, write
from liver_check import add_qboxes, quality, TECH, DATES, BODY
from paths import adjusted, clipped, zscore, many, orthogonal, grouped
from attenuation import associations

OUT=WORK/"fiber_echo"
SUB=("all","return","other","pre_diary","overlap","discovery","heldouts","stable")
MODELS=("main","median","size","technical","full")
CLOCKS=("level","conditioned","change")
NUT=["upf","carb","protein","events","sodium"]


def make(d,z):
    valid=z.stool.notna()&z.later.notna()&d.m_fwd.notna()
    exact=d.base_sos_date.eq(z.stool_date)&d.wave2_sos_date.eq(z.later_date)
    t=add_qboxes(d.loc[valid&exact])
    t=t.loc[t.base_bmi_date.lt(t.gut_date)&t.base_waist_date.lt(t.gut_date)]
    t=t.dropna(subset=[*TECH,*DATES,*BODY,*NUT,*s.BEHAV,*s.MED])
    good,high=quality(t)
    t=t.loc[good&t.tech_n0.eq(3)&t.tech_n2.eq(3)].copy()
    t["second"]=t.r_gap.ge(365)&t.wave2_sos_date.lt(t.r_gut_date)
    t["earlier"]=t.base_sos_date.lt(t["first"])
    t["high"]=high.loc[t.index]
    return t


def groups(t):
    return dict(zip(SUB,(t.high.notna(),t.second,~t.second,t.earlier,~t.earlier,
                         t.role.eq("discovery"),t.role.isin(s.EVAL),t.high),strict=True))


def designs(t,z):
    c=f.covariates(t,z.loc[t.index],"stool")
    size=np.column_stack([c,clipped(t[BODY].to_numpy(float))])
    tech=np.column_stack([size,t[TECH+DATES].to_numpy(float)])
    full=np.column_stack([tech,clipped(t[NUT].to_numpy(float)),t[s.BEHAV+s.MED].to_numpy(float)])
    return dict(main=c,median=c,size=size,technical=tech,full=full)


def measures(t,k):
    cols=["med0","med2"] if k=="median" else ["sos0","sos2"]
    raw=t[cols].to_numpy(float)
    y=np.clip(raw,*np.quantile(raw,[.01,.99]))
    return ((y-y.mean(axis=0))/y[:,1].std(ddof=1)).T


def adjusted_error(c,x,m,past,post,error):
    """Independent noise in the initial exam only. Keep final outcome SD unchanged."""
    q=orthogonal(c)
    v=np.column_stack([x,m,past,post])
    v-=q@(q.T@v)
    gram=v.T@v
    noise=(1.-(q*q).sum(axis=1))@error
    ratio=1.-noise/gram[2,2]
    gram[2,2]-=noise
    if ratio<=0 or np.linalg.eigvalsh(gram).min()<=1.e-9:
        return ratio,None
    a=np.linalg.solve(gram[np.ix_([0,2],[0,2])],gram[[0,2],1])[0]
    b=np.linalg.solve(gram[:3,:3],gram[:3,3])[1]
    return float(ratio),float(a*b)


def estimate(t,z):
    g,fam=pd.factorize(t[FAM])
    info=dict(n=len(t),nf=len(fam))
    if len(fam)<f.MIN:
        return info,{}
    designs0=designs(t,z)
    x,m=zscore(clipped(t[["fiber","m_fwd"]].to_numpy(float))).T
    out={}
    influences={}
    for label,c in designs0.items():
        before,after=measures(t,label)
        out[label]={}
        for name,y in zip(CLOCKS,[after,after,after-before],strict=True):
            q=orthogonal(np.column_stack([c,before]) if name=="conditioned" else c)
            r=many(q,x,m,y,g)
            out[label][name]={k:float(np.ravel(r[k])[0]) for k in ("a","b","ab","sab","joint")}
            if name=="conditioned":
                n=len(x)
                pt,u=associations(q,np.column_stack([x,m,y]))
                check(np.isclose(r["ab"][0],pt[2,0]),"conditional coefficient")
                adj=np.sqrt((n-1)/(n-q.shape[1]-2)*len(fam)/(len(fam)-1))
                influences[label]=pd.Series(u[2,:,0]*adj,index=t.index)
    checks={}
    for label in ("main","size","full"):
        c=designs0[label]
        y=zscore(t.sos2.to_numpy(float))
        past=t.sos0.to_numpy(float)
        e=(t.sd0.to_numpy(float)**2)/t.nread0.to_numpy(float)
        checks[label]=[adjusted_error(c,x,m,past,y,e*k) for k in (0,.5,1.)]
    return dict(**info,models=out,noise=checks),influences


def compare(t,left,right,rows,vectors):
    out={}
    if not vectors[left] or not vectors[right]:
        return out
    g,names=pd.factorize(t[FAM])
    for model in MODELS:
        a=rows[left]["models"][model]["conditioned"]["ab"]
        b=rows[right]["models"][model]["conditioned"]["ab"]
        u,v=[vectors[k][model].reindex(t.index,fill_value=0.).to_numpy() for k in (left,right)]
        se=float(np.linalg.norm(grouped((u-v)[:,None],g,len(names))))
        check(se>1.e-10,"contrast variance")
        out[model]=dict(delta=a-b,se=se,p=float(2*norm.sf(abs(a-b)/se)))
    return out


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=lag.OUT/"estimates.json"
    check(s.get(parent)["code"]==sha(Path(lag.__file__)),"lag version")
    d,cal,*_=f.input_data()
    z=cal["sos"]
    t=make(d,z)
    rows,vec={},{}
    for key,ok in groups(t).items():
        rows[key],vec[key]=estimate(t.loc[ok],z)
    gaps={l:compare(t,l,r,rows,vec) for l,r in [("return","other"),("pre_diary","overlap"),
                                                 ("discovery","heldouts")]}
    reports=[v for row in rows.values() for m in row.get("models",{}).values() for v in m.values()]
    delta=[v for row in gaps.values() for v in row.values()]
    size=len(SUB)*len(MODELS)*len(CLOCKS)+len(gaps)*len(MODELS)
    tests=[x["joint"] for x in reports]+[x["p"] for x in delta]
    for v,h in zip(reports+delta,adjusted(tests,size=size),strict=True):
        v["holm"]=float(h)
    print("ECHO",len(tests),size)
    for key,r in rows.items():
        print("GROUP",key,r["n"],r["nf"])
        for name,m in r.get("models",{}).items():
            print(key,name,*["%+.4f/%.4g"%(v["ab"],v["holm"]) for v in m.values()])
        if "noise" in r:
            print("ERROR",key,r["noise"]["full"])
    for key,gap in gaps.items():
        print("GAP",key," ".join("%s %+.4f/%.3g/%.3g"%(k,v["delta"],v["p"],v["holm"])
                                  for k,v in gap.items()))
    OUT.mkdir(mode=0o700)
    dest=OUT/"estimates.json"
    write(dest,dict(code=sha(Path(__file__)),parent=sha(parent),subsets=rows,gaps=gaps,planned=size))
    print("ECHO VERIFIED",sha(dest))


if __name__=="__main__":
    main()
