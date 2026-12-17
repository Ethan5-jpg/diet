"""Translate the fitted PE interactions to portions, diary units and abundance.

The estimates compare adjusted means at two intakes, evaluated at pooled
quartiles of bacterial abundance. They are not effects of changing a diet.
"""
import pe_core as p
import pe_stats as st
import pe_vegetable as veg
import pe_cooked as ck
import pe_taxa as tax
import numpy as np
from inventory import check


def diets(r):
    q=veg.daily(r.t,p.co.AWAY)
    h=veg.means(r.t,q)
    early=r.t.x_predicted.to_numpy(float)
    cook=ck.codes(r.t)[ck.COOK]
    diary=h.fiber.where(h.days.ge(3)).to_numpy(float)
    return dict(fiber=(early,[13.,15.]),cooked=(cook,[2.,4.]),veg=(diary,[2.,3.]))


def prepare(r,name,food,points,marker):
    ok=np.isfinite(food)
    x=food[ok]
    d=r.d[ok]
    y=p.scaled(r.y[ok])
    g=p.groups(r.g[ok])
    if name=="cooked":
        dose=np.log1p(x)
        anchors=np.log1p(points)
    else:
        dose=x
        anchors=np.array(points)
    ref=r.a.raw[:,0] if name=="fiber" else dose
    bounds=np.quantile(ref,[.01,.99])
    width=float(np.diff(np.clip(anchors,*bounds))[0]/p.clipped(ref).std(ddof=1))
    u=(np.clip(dose,*bounds)-p.clipped(ref).mean())/p.clipped(ref).std(ddof=1)
    raw=r.raw[r.sel][ok]
    value=raw.sum(1) if marker=="triad" else raw[:,p.LABELS.index(marker)]
    if name=="veg":
        z=p.io.dosage(np.log1p(value/.0001))
    else:
        z=tax.axis(r.ab,r.raw)[marker][r.sel][ok]
    ab=np.quantile(value,[.25,.75],method="nearest")
    loc=np.quantile(z,[.25,.75],method="nearest")
    inside=all(np.all((np.min(x[d==i])<=np.array(points))&(np.array(points)<=np.max(x[d==i]))) and
               np.all((np.min(z[d==i])<=loc)&(loc<=np.max(z[d==i]))) for i in (0,1))
    out=dict(n=len(g),points=points,ab_percent=(ab*100.).tolist(),z=loc.tolist(),
             support=bool(inside),width=width)
    return out,u,z,d,y,g,r.c[ok]


def effect(c,x,d,z,y,g,levels,width):
    b,u,*_=p.st.fit(np.c_[c,d,z,d*z],np.c_[x,d*x,x*z,d*x*z],y,g)
    def lin(w):
        return p.st.interval(w@b,u@w)
    row={"gap":lin(np.array([0.,0.,0.,1.]))}
    check(np.isclose(row["gap"]["beta"],st.single(c,x,d,z,y,g)[0]["gap"]["beta"]),"model identity")
    for i,tag in enumerate(("no","yes")):
        w=width*np.array([[1.,i,v,i*v] for v in levels])
        row[tag]=dict(low=lin(w[0]),high=lin(w[1]),difference=lin(w[1]-w[0]))
    row["spread"]=lin(width*np.diff(levels)[0]*np.array([0.,0.,0.,1.]))
    check(np.isclose(row["spread"]["beta"],row["yes"]["difference"]["beta"]-
                     row["no"]["difference"]["beta"]),"difference")
    return row


def main():
    p.prepare()
    p.result("pe_vegetable")
    p.result("pe_taxa")
    r=p.cohort()
    data={}
    tests=[]
    for name,(w,anchors) in diets(r).items():
        for marker in ("triad",*p.LABELS):
            meta,x,z,d,y,g,c=prepare(r,name,w,anchors,marker)
            label=name+"."+marker
            data[label]=meta
            for k in ("change","conditioned"):
                v=effect(p.precov(c,d,y,k),x,d,z,p.series(y)[k],g,meta["z"],meta["width"])
                meta[k]=v
                tests.extend(list(v["yes"].values())+list(v["no"].values())+[v["spread"]])
    p.st.correct(tests,"holm")
    for k,m in data.items():
        print("UNITS",k,m["n"],m["support"],p.nums(*m["ab_percent"],m["width"]))
        for clock in ("change","conditioned"):
            a=m[clock]
            print(k,clock,"gap",p.nums(a["gap"]["beta"]),
                  *[p.nums(v["beta"],*v["ci"]) for v in
                  (a["no"]["low"],a["no"]["high"],a["yes"]["low"],a["yes"]["high"],a["spread"])],
                  p.nums(a["spread"]["holm"]))
    p.write(__file__,data,["pe_vegetable","pe_taxa"])


if __name__=="__main__":
    main()
