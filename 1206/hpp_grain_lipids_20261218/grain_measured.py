"""Do survey-predicted and observed source intakes capture the same stool association?

Use the exact family split from the three-panel analysis in both directions
and the five-fold out-of-fold predictions. Standardize in each validation set.
Jackknife comparisons are paired within family and conditional on fitted scores.
Residual associations may reflect measurement error or other dietary habits.
"""
import gbase as g
import gproxy as z
import gserum as a
import gresample as r
import grain_three_panel as tr
from gbase import p,check
import numpy as np

SOURCES=tuple(sorted({x for x,_,_ in tr.CASES}|{"bread","nonpotato_minus_veg"}))
METRICS=("observed","predicted","observed_given_pred","pred_given_observed","difference")


def slopes(c,x,y,h):
    raw,ur,_=r.delete(c,x[:,[0]],y,h)
    est,ue,_=r.delete(c,x[:,[1]],y,h)
    both,ub,_=r.delete(c,x,y,h)
    b=np.r_[raw,est,both,raw-est]
    u=np.c_[ur,ue,ub,ur-ue]
    return {k:p.st.interval(b[j],u[:,j]) for j,k in enumerate(METRICS)}


def checkset(c,y,gid,fitted,truth,keys):
    m=p.io.dosage(y)
    h=p.groups(gid)
    out={}
    for j,k in enumerate(keys):
        x=np.c_[truth[:,j],fitted[:,j]]
        check(len(x)>=60 and np.count_nonzero(x[:,0])>=30,"observed support")
        z0=x-x.mean(0)
        slope=(z0[:,1]@z0[:,0])/(z0[:,1]@z0[:,1])
        row={code:slopes(c,p.io.dosage(x),m[:,i],h) for i,code in enumerate(g.SPECIES)}
        out[k]=dict(n=len(x),nf=int(h.max()+1),support=g.count(x[:,0]>0),
                    r=float(np.corrcoef(x.T)[0,1]),calibration=float(slope),taxa=row)
    return out


def main():
    g.prepare()
    old=g.result("grain_validate")
    triple=g.result("grain_three_panel")
    t,q,h,c,obs=z.donor()
    v=a.inputs()
    ab,idx=p.pa.sf.stool(t,v["taxa"])
    check(idx.equals(t.index) and not set(t[g.FAM])&set(v["family"]),"independent panel")
    m=g.logeb(ab,v["taxa"])
    src=z.features(q)
    food=obs[list(SOURCES)].to_numpy(float)
    train=tr.split(h)
    check(train.sum()==triple["calibration"] and (~train).sum()==triple["first"],"family split")
    cv=z.cross(q,h,food)[0]
    out={"cross":checkset(c,m,h,cv,food,SOURCES)}
    for key,row in out["cross"].items():
        check(np.isclose(row["r"],old["info"][key]["cross_r"]),"held-out correlation")
    for tag,keep in [("primary",~train),("swapped",train)]:
        fit=z.predict(src[~keep],food[~keep],src[keep])
        out[tag]=checkset(c[keep],m[keep],h[keep],fit,food[keep],SOURCES)
    for metric in METRICS:
        print("METRIC",metric,a.correct([w[metric] for obj in out.values() for d in obj.values()
                                       for w in d["taxa"].values()]))
    for tag,rows in out.items():
        for key,u in rows.items():
            if tag=="cross":
                print("CAL",key,u["n"],u["support"],g.show(u["r"],u["calibration"]))
                for name,w in u["taxa"].items():
                    print("VALID",key,name,*[g.show(w[j]["beta"],w[j]["p"],w[j]["holm"]) for j in METRICS])
            else:
                print("SPLIT",tag,key,*[g.show(w["observed"]["beta"],w["predicted"]["beta"])
                      for w in u["taxa"].values()])
    g.write(__file__,out,["grain_validate","grain_three_panel"])


if __name__=="__main__":
    main()
