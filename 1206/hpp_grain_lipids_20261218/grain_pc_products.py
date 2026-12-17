"""Repeat calibration and both path regressions using disjoint families.

Compare weekly quantities and diary predictions on identical endpoints.
Apply additional date and coverage terms only to the outcome equation.
Keep the baseline first equation intact for the within-cohort product
even when the serum regression conditions on later measurements.
"""
import gbase as g
import gassay as u
import gproxy as z
import gserum as a
import gmed as med
import grain_breakfast as br
import grain_transport as tr
import grain_three_panel as triple
from gbase import p,check
import numpy as np

KEYS=("breakfast","bread")
CASES=(("proxy_breakfast",br.LIPID),("cereal",br.LIPID),
       ("proxy_bread","pce_38:5"),("bread","pce_38:5"))
DRAWS=2999
SEED=744521


def paired_first(basic,updated):
    # Row indices use the metric names to preserve the original scale.
    names=tr.METRICS
    z0=updated[:,:2].copy()
    a0=basic[names.index("paired"),:2]
    get=lambda key:z0[names.index(key)]
    check(np.allclose(get("external"),basic[names.index("external"),:2]),"shared external a")
    get("paired")[:]=a0
    get("gap")[:]=a0-get("external")
    get("internal_ab")[:]=a0*get("b")
    get("internal_index")[:]=a0*get("interaction")
    # Omit conditional within-panel products requiring recovery of the
    # moderated outcome model main slopes. Keep both external endpoints.
    use=[i for i,k in enumerate(names) if not k.startswith("internal_") or k in ("internal_ab","internal_index")]
    return {names[i]:z0[i] for i in use}


def once(tx,sx,y,c,cc,dc,ii,jj):
    item=np.isfinite(y).all(1)&np.isfinite(tx).all(1)
    good=np.isfinite(sx).all(1)
    s=(sx,good,dc,None)
    first=tr.refit((tx,item,c,y),s,ii,jj,False)
    second=tr.refit((tx,item,cc,y),s,ii,jj,False)
    if first is None or second is None:
        return
    return {"base":paired_first(first,first),"both":paired_first(first,second)}


def run(v,values,q,obs,c,h,logs,train,draws):
    src=z.features(q)
    dest=z.features(v["t"])
    y=obs[list(KEYS)].to_numpy(float)
    hold=~train
    reports=a.reports(q).loc[hold]
    n=len(v["t"])
    n0=hold.sum()
    out=np.vstack([src[hold],dest])
    cc=br.controls(v,values,br.LIPID)["both"]
    # Targets have complete pairs in each resample by construction. A
    # different included target adds a constant 1 to the coverage counts.
    def step(i,j,k):
        predictions=z.predict(src[train][i],y[train][i],out)
        rows={}
        for name,lipid in CASES:
            if name.startswith("proxy_"):
                x=predictions[:,KEYS.index(name[6:])]
                x0,x1=x[:n0],x[n0:]
            else:
                x0=reports[name].to_numpy(float)
                x1=v["x"][name].to_numpy(float)
            w=once(np.c_[x1,v["logs"]],np.c_[x0,logs[hold]],values[lipid],
                   v["c"],cc,c[hold],k,j)
            if w is not None:
                for tag,metrics in w.items():
                    rows[name+"|"+tag]=metrics
        return rows
    base=step(np.arange(train.sum()),np.arange(n0),np.arange(n))
    check(len(base)==2*len(CASES),"all comparisons")
    if draws==0:
        return base
    rng=np.random.default_rng(SEED)
    res=[med.si.resampler(p.groups(w)) for w in [h[train],h[hold],v["family"]]]
    sims={k:[] for k in base}
    for b in range(draws):
        row=step(*[fn(rng) for fn in res])
        for key,v0 in row.items():
            sims[key].append(np.array(list(v0.values())))
        if b%500==0:
            print("REFIT",b+1,flush=True)
    return base,sims


def main():
    g.prepare()
    old=g.result("grain_breakfast")
    g.result("grain_three_panel")
    g.result("grain_date_screen")
    t,q,h,c,obs=z.donor()
    v=a.inputs()
    ab,idx=p.pa.sf.stool(t,v["taxa"])
    check(idx.equals(t.index) and not set(t[g.FAM])&set(v["family"]),"separate panels")
    logs=g.logeb(ab,v["taxa"])
    vals,_=u.stored(v,u.fields())
    check(np.isfinite(vals[br.LIPID]).all(),"common coverage intercept")
    train=triple.split(h)
    args=(v,vals,q,obs,c,h,logs)
    reverse=run(*args,~train,0)
    base,sims=run(*args,train,DRAWS)
    rows={}
    for key,metrics in base.items():
        n=len(sims[key])
        check(n>=.98*DRAWS,"family draws")
        lo,hi=np.quantile(sims[key],[.025,.975],axis=0)
        name,tag=key.split("|")
        if name=="cereal":
            check(np.isclose(metrics["interaction"][0],old["tests"][name][tag]["E"]["beta"]),"weekly anchor")
        estimates={}
        for j,k in enumerate(g.SPECIES):
            item={label:dict(beta=float(z0[j]),ci=[float(lo[i,j]),float(hi[i,j])],
                     swapped=float(reverse[key][label][j]))
                  for i,(label,z0) in enumerate(metrics.items())}
            estimates[k]=item
            print("PRODUCT",key,k,n,*[med.contrast(item[m]) for m in
                  ("external","ab","interaction","index","internal_index")],
                  g.show(item["index"]["swapped"]))
        rows[key]=dict(valid=n,results=estimates)
    g.write(__file__,dict(rows=rows,draws=DRAWS,seed=SEED),
            ["grain_breakfast","grain_three_panel","grain_date_screen"])


if __name__=="__main__":
    main()
