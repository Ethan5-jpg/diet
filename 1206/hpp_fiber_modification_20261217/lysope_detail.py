"""Post-screen stress tests for the leading three-taxon x fiber interaction.

LysoPE 18:1 is an assay annotation selected by phenotype_scan. The original
search multiplicity still applies. All variants use actual paired values.
The second stool follows the outcome and serves as a temporal comparator.
"""
import study_io as io
import panels as pa
import interaction_stats as st
import dxa_timing as dt
import serum_order_refit as foods
import serum_cohort as co
from paths import orthogonal,zscore,clipped
from features import panel_indices
from inventory import FAM, check
import numpy as np
import pandas as pd
from scipy.stats import rankdata,norm

FIELD="lipid:lysope_18:1"
TAXA=("bromii","adolescentis","rectale")


def data():
    a,t,(_,waves,meta,parts),ab=pa.serum()
    pair=np.column_stack([w.loc[t.index,FIELD].to_numpy(float) for w in waves])
    keep=np.isfinite(pair).all(axis=1)
    check(keep.sum()==129,"assay coverage")
    return a,t,parts,ab,keep,pair


def normal(v):
    return norm.ppf((rankdata(v)-.5)/v.size)


def targets(v):
    y=pa.sf.scaled(v)
    out={"standard":y,"raw":(v-v.mean(0))/v[:,1].std(ddof=1)}
    if (v>0).all():
        out["log"]=pa.sf.scaled(np.log(v))
    u=normal(v).reshape(v.shape)
    out["rank"]=(u-u.mean(0))/u[:,1].std(ddof=1)
    return out


def huber(c,x,z,y):
    # Refit the complete design. Cutoff fixed before this sensitivity run.
    a=np.c_[orthogonal(c),x,z,x*z]
    b=np.linalg.lstsq(a,y,rcond=None)[0]
    for j in range(200):
        e=y-a@b
        sigma=np.median(abs(e-np.median(e)))/.67448975
        w=np.minimum(1.,1.345*sigma/np.maximum(abs(e),1.e-10))**.5
        new=np.linalg.lstsq(a*w[:,None],y*w,rcond=None)[0]
        if np.max(abs(new-b))<1.e-7:
            break
        b=new
    return dict(beta=float(new[-1]),steps=j+1,converged=j<199)


def contrasts(c,x,z,y,g,deep=False):
    out={}
    for key,design,target in (("prior",c,y[:,0]),("follow",c,y[:,1]),("change",c,y[:,1]-y[:,0]),
                              ("conditioned",np.c_[c,y[:,0]],y[:,1])):
        row=st.product(design,x,z,target,g,draws=19999 if deep else 0,seed=521191)
        if deep:
            row.update(deletion=dt.deletions(design,x,z,target,g),huber=huber(design,x,z,target))
        out[key]=row
    st.check_clock(out)
    return out


def markers(ab,taxa):
    v=ab[:,panel_indices(taxa)]
    total=v.sum(1)
    out={"triad":np.log1p(total/1.e-4),"pseudo_5":np.log1p(total/1.e-5),
         "pseudo_3":np.log1p(total/1.e-3),"sum":total,"rank":normal(total)}
    for j,k in enumerate(TAXA):
        out[k]=np.log1p(v[:,j]/1.e-4)
        out["omit_"+k]=np.log1p((total-v[:,j])/1.e-4)
    return out


def sensitivity(a,t,parts,ab,keep,pair,reference):
    d,q,tr,_,recipes,_,taxa=parts[:7]
    values=targets(pair[keep])
    c=a.controls["full"]
    v=t.loc[keep]
    x,score,h,z=io.dosage(a.raw)[keep].T
    g=pd.factorize(v[FAM])[0]
    y=values["standard"]
    rows={}
    for key,cov in pa.risk.designs(t).items():
        deep=key in ("basic","combined")
        rows[key]=r=contrasts(cov[keep],x,z,y,g,deep)
        if deep:
            model="full" if key=="combined" else key
            old=reference["results"]["species."+model]["rows"]
            matched={w["phase"]:w for w in old if w["trait"]==FIELD and w["marker"]=="three"}
            for clock,sub in r.items():
                check(np.isclose(sub["beta"],matched[clock]["beta"]) and
                      np.isclose(sub["p"],matched[clock]["p"]),"molecular replay")
    adj=c[keep]
    for name,target in values.items():
        if name!="standard":
            rows["y."+name]=contrasts(adj,x,z,target,g)
    for name,xnew in recipes.items():
        if name!="predicted":
            xx=io.dosage(t["x_"+name].to_numpy(float))[keep]
            rows["diet."+name]=contrasts(adj,xx,z,y,g)
    src=foods.food_matrix(t,d,q,tr)
    proxy=io.dosage(foods.calibrated(src,np.arange(len(src[0]))))[keep]
    xf,xu=proxy.T
    rows["diet.full"]=contrasts(adj,xf,z,y,g)
    rows["diet.mutual"]=contrasts(np.c_[adj,xu,xu*z],xf,z,y,g)
    rows["diet.upf"]=contrasts(np.c_[adj,xf,xf*z],xu,z,y,g)
    rows["diet.plant_mutual"]=contrasts(np.c_[adj,xu,xu*z],x,z,y,g)
    for name,axis in markers(ab,taxa).items():
        m=io.dosage(axis)[keep]
        if name=="triad":
            check(np.allclose(m,z),"three marker")
        else:
            rows["axis."+name]=contrasts(adj,x,m,y,g)
    rows["joint"]=contrasts(np.c_[adj,score,h,x*score,x*h],x,z,y,g)
    rows["curved"]=contrasts(np.c_[adj,x*x,z*z],x,z,y,g)
    host=io.dosage(v[["age_calendar_years","sex_code","bmi"]].to_numpy(float))
    rows["host_cross"]=contrasts(np.c_[adj,host*x[:,None],host*z[:,None]],x,z,y,g)
    rows["uncensored"]=contrasts(adj,zscore(a.raw)[keep,0],zscore(a.raw)[keep,3],values["raw"],g)
    rows["rank_all"]=contrasts(adj,normal(x),normal(z),values["rank"],g)
    rows["matched_scale"]=contrasts(adj,*io.dosage(a.raw[keep][:,[0,3]]).T,y,g)
    # Avoid an arbitrary statement that absence of treatment records is non-use.
    for key,flag in pa.risk.restrictions(v).items():
        sel=flag.to_numpy(bool)
        if sel.all() or v.loc[sel,FAM].nunique()<60:
            continue
        page=contrasts(adj[sel],x[sel],z[sel],y[sel],pd.factorize(g[sel])[0])
        for entry in page.values():
            entry["n"]=int(sel.sum())
        rows["subset."+key]=page
    # Conditional contrast accounting for possible modification by the prior measurement.
    extra=st.product(np.c_[adj,y[:,0],x*y[:,0],z*y[:,0]],x,z,y[:,1],g,draws=9999)
    return rows,extra


def swap(a,t,parts,keep,pair):
    use=t.gut2_date.gt(t.y1).to_numpy()&keep
    u=t.loc[use]
    taxa=parts[6]
    second,ix=pa.sf.stool(u,taxa,co.AWAY)
    check(ix.equals(u.index) and len(u)>75,"reverse comparator")
    z1=io.dosage(a.raw[use,3])
    z2=io.dosage(markers(second,taxa)["triad"])
    x=io.dosage(a.raw[use,0])
    y=pa.sf.scaled(pair[use])
    c=a.controls["full"][use]
    g=pd.factorize(u[FAM])[0]
    rows=dict(early=contrasts(c,x,z1,y,g),late=contrasts(c,x,z2,y,g))
    c=np.c_[c,y[:,0]]
    b,w,*_=st.fit(c,np.c_[x,z1,z2,x*z1,x*z2],y[:,1],g)
    return dict(n=len(g),nf=int(g.max())+1,after=float((u.gut2_date-u.y1).dt.days.median()),
                correlation=float(np.corrcoef(z1,z2)[0,1]),rows=rows,
                early=st.interval(b[-2],w[:,-2]),late=st.interval(b[-1],w[:,-1]),
                difference=st.interval(b[-2]-b[-1],w[:,-2]-w[:,-1]))


def main():
    io.preflight()
    reference=io.result("phenotype_scan")
    a,t,parts,ab,keep,pair=data()
    rows,extra=sensitivity(a,t,parts,ab,keep,pair,reference)
    reverse=swap(a,t,parts,keep,pair)
    grid=[w for page in rows.values() for w in page.values()]+[extra]
    grid.extend([reverse[k] for k in ("early","late","difference")])
    grid.extend([r for page in reverse["rows"].values() for r in page.values()])
    hits=int(st.correct(grid,"holm_post"))
    core=rows["combined"]
    for name,r in core.items():
        print(name,*[round(r[k],6) for k in ("beta","p","score_p")],
              *[round(r[k]["beta"],5) for k in ("low","high","huber")],r["deletion"])
    print("SENSITIVITY",a.nf,int(keep.sum()),int(t.loc[keep,FAM].nunique()),len(grid),hits)
    for k,v in rows.items():
        print(k,v["follow"].get("n",int(keep.sum())),
              *[round(v[s][k0],5) for s in ("follow","change","conditioned") for k0 in ("beta","p")])
    print("SWAP",reverse["n"],reverse["after"],reverse["correlation"],
          *[round(reverse["rows"][key]["conditioned"]["beta"],5) for key in ("early","late")],
          reverse["difference"])
    result=dict(n=int(keep.sum()),nf=int(t.loc[keep,FAM].nunique()),rows=rows,history_cross=extra,
                swap=reverse,tests=len(grid),hits=hits)
    io.save(__file__,result,["interaction_stats.py","panels.py","dxa_timing.py"],["phenotype_scan"])


if __name__=="__main__":
    main()
