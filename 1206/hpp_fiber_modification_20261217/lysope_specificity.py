"""Which exposure and which time define the post-screen LysoPE product?

Formally compare proxy coefficients on the same people with a stacked
family sandwich. Fit the two proxy products jointly as a sensitivity.
Check dietary-history heterogeneity with all lower-order terms and compare
flanking stool products. Assay and subgroup choices are post-selection.
"""
import study_io as io
import lysope_detail as ld
import interaction_stats as st
import serum_cohort as co
import serum_exposure as ex
import serum_foods as foods
import numpy as np
import pandas as pd
from inventory import FAM,check
from features import panel_indices
from paths import orthogonal


def single(c,x,z,y,g):
    b,u,*_=st.fit(c,np.c_[x,z,x*z],y,g)
    return b[2],u[:,2]


def compare(c,x,z,other_x,other_z,y,g):
    a,u=single(c,x,z,y,g)
    b,v=single(c,other_x,other_z,y,g)
    main=np.c_[c,x,z,other_x,other_z]
    prod=np.c_[x*z,other_x*other_z]
    beta,w,*_=st.fit(main,prod,y,g)
    return dict(first=st.interval(a,u),second=st.interval(b,v),gap=st.interval(a-b,u-v),
                unique_1=st.interval(beta[0],w[:,0]),unique_2=st.interval(beta[1],w[:,1]),
                joint_gap=st.interval(beta[0]-beta[1],w[:,0]-w[:,1]))


def moderation(c,x,z,y,g,d,prior=None):
    # The group modifies both main terms and the product. For the
    # conditioned stage let the prior-outcome slope also vary by history.
    q=np.c_[c,d,d*x,d*z,x,z]
    if prior is not None:
        q=np.c_[q,prior*d]
    b,u,*_=st.fit(q,np.c_[x*z,d*x*z],y,g)
    return dict(zero=st.interval(b[0],u[:,0]),one=st.interval(b.sum(),u.sum(1)),
                gap=st.interval(b[1],u[:,1]))


def exposures(t,parts):
    d,q,tr=parts[:3]
    v,y,test=ld.foods.food_matrix(t,d,q,tr)
    n=ex.predictors(t).shape[1]
    master=ld.foods.calibrated((v,y,test),np.arange(len(v)))
    others=foods.model(v[:,n:],y[:,0],test[:,n:])[0]
    primary=t.x_predicted.to_numpy(float)
    check(np.allclose(primary,foods.model(v[:,:n],y[:,0],test[:,:n])[0]),"plant-only survey")
    # Exact decomposition of the extended fiber predictor, centered on
    # the training means. Do not sum separate simple regressions.
    _,recipe=foods.model(v,y[:,0],test)
    terms=ex.transform(test,recipe["scale"])*np.array(recipe["weights"])
    left,right=terms[:,:n].sum(1),terms[:,n:].sum(1)
    check(np.allclose(left+right+recipe["intercept"],master[:,0]),"proxy composition")
    out=dict(plant=primary,extended=master[:,0],upf=master[:,1],other=others,
             plant_part=left,other_part=right)
    raw=ex.predictors(t).to_numpy(float)
    for j,k in enumerate(co.FOODS):
        out["item_"+k]=np.where(np.isfinite(raw[:,j]),raw[:,j],recipe["scale"][2][j])
    return {k:io.dosage(x) for k,x in out.items()}


def association(t,a,ab,parts,mask,pair):
    proxy=exposures(t,parts)
    v=t.loc[mask]
    g=pd.factorize(v[FAM])[0]
    x=proxy["plant"][mask]
    z=io.dosage(a.raw)[mask,3]
    y=ld.pa.sf.scaled(pair[mask])
    c=a.controls["full"][mask]
    clock={"follow":(c,y[:,1]),"prior":(c,y[:,0]),"change":(c,y[:,1]-y[:,0]),
           "conditioned":(np.c_[c,y[:,0]],y[:,1])}
    rows={}
    corr={}
    for name,vector in proxy.items():
        if name=="plant":
            continue
        other=vector[mask]
        corr[name]=float(np.corrcoef(x,other)[0,1])
        for time,(cov,target) in clock.items():
            if name.startswith("item_"):
                r=st.product(cov,other,z,target,g)
                rows["items."+name+"."+time]=dict(single=r)
            else:
                rows["proxy."+name+"."+time]=compare(cov,x,z,other,z,target,g)
    axes=ld.markers(ab,parts[6])
    for k in ld.TAXA:
        m=io.dosage(axes["omit_"+k])[mask]
        for time,(cov,target) in clock.items():
            rows["omit."+k+"."+time]=compare(cov,x,z,x,m,target,g)
    # Each taxon's products appear jointly. These are not log of their sum.
    sep=np.column_stack([io.dosage(axes[k])[mask] for k in ld.TAXA])
    for time,(cov,target) in clock.items():
        individual=st.product(np.c_[cov,sep,x[:,None]*sep],x,z,target,g)
        b,u,*_=st.fit(np.c_[cov,x,sep],x[:,None]*sep,target,g)
        rows["single_species."+time]=dict(vector=st.wald(b,u),increment=individual)
    counts={}
    for which,k,cats in (("any",co.STABLE,[0,1,2]),("other",co.STABLE,[0,2]),
                          ("weekly",co.WEEKLY,[1,2,3,4])):
        sel=v[k].isin(cats).to_numpy()
        d=v.loc[sel,k].ne(cats[0]).to_numpy(float)
        if min(d.sum(),len(d)-d.sum())<35:
            continue
        counts[which]=[int(len(d)-d.sum()),int(d.sum())]
        groups=pd.factorize(g[sel])[0]
        for time,(cov,target) in clock.items():
            early=y[sel,0] if time=="conditioned" else None
            rows["history."+which+"."+time]=moderation(cov[sel],x[sel],z[sel],target[sel],
                                                         groups,d,early)
    sel=t.gut2_date.gt(t.y1).to_numpy()&mask
    u=t.loc[sel]
    b,ix=ld.pa.sf.stool(u,parts[6],co.AWAY)
    check(ix.equals(u.index),"second stool order")
    z1=io.dosage(a.raw[sel,3])
    z2=io.dosage(ld.markers(b,parts[6])["triad"])
    x0=io.dosage(a.raw[sel,0])
    ys=ld.pa.sf.scaled(pair[sel])
    groups=pd.factorize(u[FAM])[0]
    for time,(cov,target) in dict(follow=(a.controls["full"][sel],ys[:,1]),
                                  prior=(a.controls["full"][sel],ys[:,0]),
                                  change=(a.controls["full"][sel],ys[:,1]-ys[:,0]),
                                  conditioned=(np.c_[a.controls["full"][sel],ys[:,0]],ys[:,1])).items():
        rows["timing."+time]=compare(cov,x0,z1,x0,z2,target,groups)
    return rows,corr,counts


def main():
    io.preflight()
    parent=io.result("lysope_detail")
    a,t,parts,ab,mask,pair=ld.data()
    rows,corr,n=association(t,a,ab,parts,mask,pair)
    check(np.isclose(rows["timing.conditioned"]["joint_gap"]["beta"],
                     parent["swap"]["difference"]["beta"]),"same swap")
    check(np.isclose(rows["proxy.extended.follow"]["first"]["beta"],
                     parent["rows"]["combined"]["follow"]["beta"]),"same primary")
    alltests=[r for group in rows.values() for r in group.values()]
    n1=int(st.correct(alltests,"holm"))
    gaps=[r["gap"] for r in rows.values() if "gap" in r]
    n2=int(st.correct(gaps,"holm_gap"))
    print("HISTORY",n,"CORR",corr)
    print("HOLM",len(alltests),n1,len(gaps),n2)
    for label,r in rows.items():
        if label.endswith((".follow",".conditioned")):
            print(label,*(str(k)+"="+str(round(v["beta"],4)) for k,v in r.items()
                          if k!="vector" and k!="joint_gap"),
                  *[round(v["p"],6) for k,v in r.items() if k in ("gap","single","increment")])
    io.save(__file__,dict(rows=rows,correlations=corr,histories=n,tests=len(alltests),passed=n1),
            ["panels.py","lysope_detail.py","interaction_stats.py","dxa_timing.py"],["lysope_detail"])


if __name__=="__main__":
    main()
