"""Is the vegetable-block result present without the external food model?

Post-selection tests on actual questionnaire amounts, complete cases only.
Check all six quantities, four outcome specifications and four gut measures.
Avoid assigning missing portions to zero. Compare raw and cooked directly.
"""
import pe_core as p
import pe_stats as st
import pe_taxa as tax
import numpy as np
from scipy.stats import rankdata,norm
from inventory import check
from itertools import product

COOK="vegetable_cooked"
RAW="vegetable_raw"


def codes(t):
    a=p.co.quantities(t)
    return {k:a[k].to_numpy(float) for k in p.co.FOODS}


def axes(r):
    return {k:x[r.sel] for k,x in tax.axis(r.ab,r.raw).items() if k in (*p.LABELS,"triad")}


def scan(r):
    data={}
    tests=[]
    scores=[]
    for field,arr in codes(r.t).items():
        ok=np.isfinite(arr)
        g=p.groups(r.g[ok])
        x=p.io.dosage(np.log1p(arr[ok]))
        y=p.scaled(r.y[ok])
        d=r.d[ok]
        for key,z in axes(r).items():
            for clock,resp in p.series(y).items():
                c=p.precov(r.c[ok],d,y,clock)
                h,u,w=st.single(c,x,d,z[ok],resp,g)
                h.update(n=len(g),nf=len(set(g)))
                data[".".join((field,key,clock))]=h
                tests.append(h["gap"])
                score=np.zeros(r.nf)
                score[p.pd.factorize(r.g[ok])[1]]=w
                scores.append(score)
    check(len(tests)==96,"source grid")
    st.signs(tests,scores)
    return data


def both(c,x,u,z,d,y,g):
    # Different dietary columns, the same people, outcomes, moderator and scale.
    a,l,_=st.single(c,x,d,z,y,g)
    b,h,_=st.single(c,u,d,z,y,g)
    q=np.c_[c,z,d,d*z,x,d*x,u,d*u]
    beta,inf,*_=p.st.fit(q,np.c_[x*z,u*z,x*d*z,u*d*z],y,g)
    return dict(cooked=a["gap"],other=b["gap"],contrast=st.compare(a["gap"],l,b["gap"],h),
           own=p.st.interval(beta[2],inf[:,2]),alt=p.st.interval(beta[3],inf[:,3]),
           unique=p.st.interval(beta[2]-beta[3],inf[:,2]-inf[:,3]))


def contrasts(r):
    data={}
    v=codes(r.t)
    a,b=v[COOK],v[RAW]
    block=p.ex.predictors(r.t).to_numpy(float)
    recipe=r.parts[4]["predicted"]
    contribution=p.ex.transform(block,recipe["scale"])[:,0]*recipe["weights"][0]
    remainder=r.t.x_predicted.to_numpy(float)-contribution
    tests=[]
    for tag,w in (("raw",np.log1p(b)),("remainder",remainder)):
        ok=np.isfinite(a+w)
        x=p.io.dosage(np.log1p(a[ok]))
        u=p.io.dosage(w[ok])
        y=p.scaled(r.y[ok])
        d=r.d[ok]
        for key,z in axes(r).items():
            for clock in ("change","conditioned"):
                c=p.precov(r.c[ok],d,y,clock)
                row=both(c,x,u,z[ok],d,p.series(y)[clock],p.groups(r.g[ok]))
                row["n"]=len(x)
                data[".".join((tag,key,clock))]=row
                tests.extend([row["contrast"],row["unique"]])
    p.st.correct(tests,"holm")
    return data


def fit_influence(c,x,z,d,y,g):
    base,a,h=st.design(c,x,d,z)
    q=p.orthogonal(np.c_[base,a])
    w=h[:,0]-q@(q.T@h[:,0])
    b=w@y/(w@w)
    row=st.single(c,x,d,z,y,g)[0]["gap"]
    check(np.isclose(b,row["beta"]),"residualized")
    design=np.c_[q,w]
    fit=np.linalg.lstsq(design,y,rcond=1.e-10)[0]
    jack=[]
    for j in np.unique(g):
        ok=g!=j
        jack.append(np.linalg.lstsq(design[ok],y[ok],rcond=1.e-10)[0][-1])
    for _ in range(70):
        e=y-design@fit
        s=np.median(np.abs(e-np.median(e)))/.67448975
        weight=np.sqrt(np.minimum(1.,1.345*s/np.maximum(np.abs(e),1.e-14)))
        step=np.linalg.lstsq(design*weight[:,None],y*weight,rcond=1.e-10)[0]
        converged=np.max(np.abs(step-fit))<1.e-8
        fit=step
        if converged:
            break
    mass=np.bincount(g,weights=w*w)/(w@w)
    return dict(ordinary=row,low=float(min(jack)),high=float(max(jack)),
        huber=float(fit[-1]),effective=float(1/(mass@mass)),largest=float(mass.max()))


def checks(r):
    price=codes(r.t)[COOK]
    raw=p.co.fields(COOK)[0]
    exact=r.t[raw].ge(0).fillna(False).to_numpy(bool)
    sets={"observed":price,"numeric":np.where(exact,price,np.nan),
          "no_illness":np.where(r.t[p.co.STABLE].ne(1),price,np.nan)}
    out={}
    for k,v in sets.items():
        ok=np.isfinite(v)
        val=v[ok]
        x=p.io.dosage(np.log1p(val))
        c=r.c[ok]
        d=r.d[ok]
        g=p.groups(r.g[ok])
        pair=p.scaled(r.y[ok])
        y=p.series(pair)["change"]
        opts=dict(log=(c,x))
        if k=="observed":
            opts.update(raw=(c,p.io.dosage(val)),rank=(c,p.zscore(norm.ppf((rankdata(val)-.5)/len(val)))),
                        basic=(r.controls["basic"][ok],x),previous=(np.c_[c,pair[:,0],pair[:,0]*d],x))
        for label,(control,dose) in opts.items():
            for marker,z in axes(r).items():
                a=fit_influence(control,dose,z[ok],d,y,g)
                a["n"]=len(y)
                out[".".join((k,label,marker))]=a
    return out


def main():
    p.prepare()
    p.result("pe_history")
    r=p.cohort()
    weight=r.parts[4]["predicted"]["weights"][0]
    print("COOK WEIGHT",weight,flush=True)
    grid=scan(r)
    for key,row in grid.items():
        if key.startswith(COOK) or key.endswith(".triad.change"):
            a=row["gap"]
            print("GRID",key,row["n"],p.nums(row["stable"]["beta"],row["changed"]["beta"],a["beta"],
                       *a["ci"],a["p"],a["sign"],a["maxp"],a["holm"]))
    direct=contrasts(r)
    for k,v in direct.items():
        if ".change" in k:
            print("DIF",k,v["n"],p.nums(v["own"]["beta"],v["alt"]["beta"],
                 *[v[j][i] for j in ("contrast","unique") for i in ("beta","p","holm")]))
    alt=checks(r)
    for k,v in alt.items():
        a=v["ordinary"]
        print("ROB",k,v["n"],p.nums(a["beta"],a["p"],v["low"],v["high"],v["huber"],v["effective"],v["largest"]))
    p.write(__file__,dict(weight=weight,grid=grid,direct=direct,stress=alt),["pe_history"])


if __name__=="__main__":
    main()
