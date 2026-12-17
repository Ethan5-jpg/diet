"""Probe the initial Shannon x diary results, keeping paired clocks separate.

Study the source of a change coefficient, family influence with scaling
held fixed, subgroup contrasts on a common scale, and body compartments.
The stricter sample also requires earlier body measurements. Direct tests
of group differences allow relatives on opposite sides of a split.
Exploratory, motivated by primary.py, not an independent replication.
"""
import study_io as io
import panels as pa
import interaction_stats as st
import numpy as np
import pandas as pd
from inventory import check
from paths import orthogonal, zscore


def deletions(c,x,z,y,g):
    """Exact block deletion with a fresh projection if nuisance rank falls."""
    w=np.column_stack([c,x,z])
    q=orthogonal(w)
    v=x*z
    u=v-q@(q.T@v)
    weight=u/(u@u)
    b=weight@y
    e=y-q@(q.T@y)-b*u
    span=np.column_stack([q,u/np.linalg.norm(u)])
    values=[]
    for family in np.unique(g):
        sel=g==family
        a=np.eye(int(sel.sum()))-span[sel]@span[sel].T
        if np.linalg.eigvalsh(a)[0]<1.e-7:
            sub=orthogonal(w[~sel])
            r=v[~sel]-sub@(sub.T@v[~sel])
            check(r@r>1.e-7,"deletion loses product")
            values.append(float(r@y[~sel]/(r@r)))
        else:
            values.append(float(b-weight[sel]@np.linalg.solve(a,e[sel])))
    values=np.array(values)
    return dict(min=float(values.min()),max=float(values.max()),
                flips=int((values*b<=0).sum()),max_shift=float(abs(values-b).max()),
                jack_se=float(values.std()*np.sqrt(len(values)-1)))


def split_test(c,x,z,y,g,flag):
    """Two disjoint samples. Nuisance terms and main effects are free in each."""
    out={}
    terms=np.column_stack([x,z,x*z])
    vectors=[]
    for label,keep in (("in",flag),("out",~flag)):
        sub,ids=pd.factorize(g[keep])
        b,u,*_=st.fit(c[keep],terms[keep],y[keep],sub)
        out[label]=dict(n=len(sub),nf=len(ids),**st.interval(b[-1],u[:,-1]))
        vec=np.zeros(int(g.max())+1)
        vec[ids]=u[:,-1]
        vectors.append(vec)
    out["contrast"]=st.interval(out["in"]["beta"]-out["out"]["beta"],vectors[0]-vectors[1])
    return out


def dates(t,cal,ref):
    v=cal["fatmass"].loc[t.index]
    t0=t.gut_date
    t1=v.later_date
    dates=[t0,t1]+([v[ref+"_date"]] if ref else [])
    pieces=[]
    for day in dates:
        month=2*np.pi*day.dt.dayofyear.to_numpy()/365.25
        year=(day-day.min()).dt.days.to_numpy()/365.25
        pieces.extend([year,year**2,np.sin(month),np.cos(month)])
    return np.column_stack(pieces)


def probe(d,cal,ref,tables):
    a,t,data,scale=pa.dxa(d,cal,ref)
    x,m,z,p=io.dosage(a.raw).T
    v=cal["fatmass"].loc[t.index]
    g=a.groups
    study=tables[a.label]["rows"]["linear"]["shannon"]
    group=pa.p.support(d,cal,"diary" if ref else "stool").reindex(t.index)
    out=dict(n=len(g),nf=a.nf,ratio_sd=float(scale[2]),x_sd=tables[a.label]["sd"])
    timing=dates(t,cal,ref)
    # Include all first-order products with sex and pre-stool BMI as a check
    # against attributing their effect modification to Shannon diversity.
    k=zscore(t[["sex_code","base_bmi","age_calendar_years"]].to_numpy(float))
    raw=zscore(a.raw)
    if ref:
        day=v[ref+"_date"]
        out.update(median_to_diary=float((t["first"]-day).dt.days.median()),
                   median_to_stool=float((t.gut_date-day).dt.days.median()),
                   median_to_follow=float((v.later_date-day).dt.days.median()),
                   correlation=float(np.corrcoef(a.y.T)[0,1]))
    subsets={"paired":group.to_numpy()} if not ref else {}
    if ref=="stool":
        subsets={"stricter":group.to_numpy(),"scan_before":v.stool_date.lt(t["first"]).to_numpy()}
        if np.array_equal(subsets["stricter"],subsets["scan_before"]):
            subsets.pop("scan_before")
            out["stricter_equals_scan_before"]=True
        out["same_prior_in_stricter"]=int((v.stool_date.eq(v.diary_date)&group).sum())
    if not ref:
        subsets.update(heldout=t.role.isin(io.s.EVAL).to_numpy(),
                       sex=t.sex_code.eq(t.sex_code.min()).to_numpy())
    out.update(splits={},sensitivity={},components={})
    for when,(c,y) in a.series("full").items():
        base=st.product(c,x,z,y,g)
        check(np.isclose(base["beta"],study[when]["beta"]),"primary replay")
        rows=dict(main=base,drop_family=deletions(c,x,z,y,g))
        rows["dates"]=st.product(np.c_[c,timing],x,z,y,g)
        rows["other_interactions"]=st.product(np.c_[c,k,k*x[:,None],k*z[:,None]],x,z,y,g)
        rows["no_clip_xz"]=st.product(c,raw[:,0],raw[:,2],y,g)
        rows["size"]=st.product(a.series("size")[when][0],x,z,y,g)
        rows["ratio_percent_per_sd"]=float(100*np.expm1(base["beta"]*scale[2]))
        rows["ratio_percent_per_5"]=float(100*np.expm1(base["beta"]*scale[2]*5/out["x_sd"]))
        out["sensitivity"][when]=rows
        for label,flag in subsets.items():
            if min(flag.sum(),(~flag).sum())>=80:
                out["splits"][when+"."+label]=split_test(c,x,z,y,g,flag)
        outcome=dict(prior="earlier",change="change",follow="full",conditioned="past_dxa")[when]
        yy=data[outcome][1]
        pieces={}
        for i,key in enumerate(pa.p.Y):
            row=st.product(c,x,z,yy[:,i]/scale[i],g)
            row["natural"]=float(row["beta"]*scale[i])
            pieces[key]=row
        check(np.isclose(pieces["log_ratio"]["beta"],base["beta"]) and
              np.isclose(pieces["log_ratio"]["natural"],
                         pieces["log_fat"]["natural"]-pieces["log_lean"]["natural"]),"mass identity")
        out["components"][when]=pieces
    return out


def main():
    io.preflight()
    tables=io.result("primary")["tables"]
    d,cal,*_=pa.f.input_data()
    panels={ref or "later":probe(d,cal,ref,tables) for ref in ("","stool","diary")}
    contrasts=[r["contrast"] for a in panels.values() for r in a["splits"].values()]
    outcomes=[r for a in panels.values() for v in a["components"].values() for r in v.values()]
    counts=int(st.correct(contrasts,"holm")),int(st.correct(outcomes,"holm"))
    for k,v in panels.items():
        print(k,v["n"],v.get("same_prior_in_stricter"),v.get("correlation"))
        for name,r in v["sensitivity"].items():
            print(name, *(round(r[j]["beta"],4) for j in
                          ("main","dates","other_interactions","no_clip_xz","size")),
                  "deletion",*[round(r["drop_family"][j],4) for j in ("min","max")],
                  "pct5",round(r["ratio_percent_per_5"],3))
        for key,row in v["splits"].items():
            print(key,row["in"]["n"],*[round(row[j]["beta"],4) for j in ("in","out")],
                  *[round(row["contrast"][j],5) for j in ("p","holm")])
    print("HOLM", len(contrasts),len(outcomes),counts)
    io.save(__file__,dict(panels=panels,counts=counts),["interaction_stats.py","panels.py"],["primary"])


if __name__=="__main__":
    main()
