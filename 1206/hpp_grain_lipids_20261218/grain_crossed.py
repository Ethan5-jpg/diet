"""Cross the two leading food patterns and phospholipid measurements.

Use one complete set, jointly fit the two amounts and their interactions
with both bacteria, and keep both earlier blood values in the same model.
Test the difference of food contrasts across outcomes. These are contrasts
of standardized regressions, not mass ratios or calorie substitutions.
The same endpoints were selected earlier. This is not a replication study.
"""
import gbase as g
import gserum as a
import gproxy as z
import gassay as u
import gresample as r
import grain_breakfast as br
import grain_calibrated as cal
from gbase import p,check
import numpy as np

LIPIDS=("pce_38:5",br.LIPID)
FOODS={"reported":("bread","cereal"),"calibrated":("proxy_bread","proxy_breakfast"),
       "allbread":("proxy_allbread","proxy_breakfast")}
CONTRAST={"bread_pce":(1,0,0,0),"cereal_pce":(0,1,0,0),
          "bread_pc":(0,0,1,0),"cereal_pc":(0,0,0,1),
          "pce_bread_vs_cereal":(1,-1,0,0),"pc_cereal_vs_bread":(0,0,-1,1),
          "bread_pce_vs_pc":(1,0,-1,0),"cereal_pc_vs_pce":(0,-1,0,1),
          "cross":(1,-1,-1,1)}


def standardize_pairs(y0,y1):
    """Center each visit and divide by that lipid's own follow-up SD."""
    check(y0.shape==y1.shape and y0.ndim==2 and y0.shape[1]==len(LIPIDS),
          "aligned blood draws")
    check(np.isfinite(y0).all() and np.isfinite(y1).all() and
          np.all(y1.std(0,ddof=1)>0),"variable complete lipids")
    # p.scaled expects a single lipid with the two visits as columns.
    pairs=np.stack([p.scaled(np.c_[early,late]) for early,late in zip(y0.T,y1.T)],axis=2)
    return pairs[:,0,:],pairs[:,1,:]


def fit(c,x,m,fam,y):
    # All columns aligned. Two exposure terms per organism and outcome.
    ctl=np.c_[c,x,m]
    inter=np.c_[x*m[:,0,None],x*m[:,1,None]]
    q=p.orthogonal(ctl)
    check(np.linalg.matrix_rank(inter-q@(q.T@inter))==4,
          "four identifiable interaction terms")
    ans=[r.delete(ctl,inter,v,fam) for v in y.T]
    out={}
    cross=np.array(CONTRAST["cross"])
    for j,k in enumerate((*g.SPECIES,"difference")):
        def extract(z0):
            return z0[...,j*2:(j+1)*2] if j<2 else z0[...,:2]-z0[...,2:]
        b,d,loo=[np.concatenate([extract(item) for item in rows],axis=-1) for rows in zip(*ans)]
        row={key:p.st.interval(b@w,d@w) for key,w in CONTRAST.items()}
        row["cross"].update(leave=[float(np.min(loo@cross)),float(np.max(loo@cross))])
        out[k]=row
    b,d,loo=r.delete(ctl,inter,y[:,0]-y[:,1],fam)
    for j,k in enumerate(g.SPECIES):
        w=np.eye(4)[2*j]-np.eye(4)[2*j+1]
        check(np.allclose([b@w,np.linalg.norm(d@w)], [out[k]["cross"][v] for v in ("beta","se")]),
              "matched outcome difference")
    return out


def main():
    g.prepare()
    info=g.result("grain_validate")["info"]
    g.result("grain_breakfast")
    g.result("grain_bread_contrast")
    v=a.inputs()
    t,q,gid,_,obs=z.donor()
    check(not set(t[g.FAM])&set(v["family"]),"different families")
    v["x"]=v["x"].join(cal.learn(q,gid,obs,v["t"],info))
    vals,_=u.stored(v,u.fields())
    models=br.controls(v,vals,br.LIPID)
    y0,y1=[np.column_stack([vals[k][:,i] for k in LIPIDS]) for i in range(2)]
    ok=np.isfinite(np.c_[y0,y1]).all(1)
    complete=ok&v["x"][list(FOODS["reported"])].notna().all(axis=1).to_numpy()
    out={}
    for key,fields in FOODS.items():
        x=v["x"][list(fields)].to_numpy(float)
        for tag,idx in (("same",complete),("full",ok)):
            if key=="reported" and tag=="full":
                continue
            h=p.groups(v["family"][idx])
            m=p.io.dosage(v["logs"][idx])
            xx=p.io.dosage(x[idx])
            low,hi=standardize_pairs(y0[idx],y1[idx])
            check(len(h)>60,"paired support")
            for model in ("base","both","delta"):
                c=models["base" if model=="delta" else model][idx]
                c=c if model=="delta" else np.c_[c,low]
                results=fit(c,xx,m,h,hi-low if model=="delta" else hi)
                name=key+"|"+tag+"|"+model
                out[name]=dict(n=len(h),nf=int(h.max()+1),rho=float(np.corrcoef(xx.T)[0,1]),rows=results)
    for key in ("cross","simple"):
        tests=[r0 for row in out.values() for record in row["rows"].values()
               for name,r0 in record.items() if (key=="cross")==(name=="cross")]
        print("SLOTS",key,a.correct(tests))
    for name,row in out.items():
        for k,record in row["rows"].items():
            w=record["cross"]
            if k=="E" or w["p"]<.05:
                print("COMPARE",name,k,row["n"],g.show(row["rho"],*[q["beta"] for q in list(record.values())[:4]],
                      w["beta"],*w["ci"],w["p"],w["holm"],*w["leave"]))
    g.write(__file__,out,["grain_validate","grain_breakfast","grain_bread_contrast"])


if __name__=="__main__":
    main()
