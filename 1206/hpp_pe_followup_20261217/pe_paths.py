"""History-specific indirect associations and exposure-by-mediator components.

M and X may interact, and D modifies each slope. Shared control coefficients
match the PE interaction model. Fit separate triad and score models and one
parallel three-mediator model. For the conditional sensitivity both equations
also contain the earlier PE value and its history interaction. This is an
association conditional on a post-report variable, not a natural effect.
"""
import pe_core as p
import pe_cooked as ck
import pe_stats as st
import serum_refit as refit
import numpy as np
from inventory import check
from paths import orthogonal

DRAWS=1999
SEED=173913
MODEL=("triad","score","parallel")
CLOCK=("prior","follow","change","conditioned")


def solve(x,y):
    b,_,rank,_=np.linalg.lstsq(x,y,rcond=1.e-10)
    check(rank==x.shape[1],"distinguishable effects")
    return b


def paths(c,d,x,m,y,names):
    # Restrict the shared covariate space once. Preserve every lower-order term.
    m=np.asarray(m).reshape(len(x),-1)
    n=m.shape[1]
    check(n==len(names),"path names")
    q=orthogonal(np.c_[c,d])
    a=np.c_[x,x*d,m,m*d[:,None],m*x[:,None],m*(x*d)[:,None],y]
    v=a-q@(q.T@a)
    first=solve(v[:,:2],v[:,2:2+n])
    second=solve(v[:,:-1],v[:,-1])[2:].reshape(4,n)
    values={}
    for i,label in enumerate(("stable","changed")):
        aa=first[0]+i*first[1]
        b=second[0]+i*second[1]
        slope=second[2]+i*second[3]
        for j,k in enumerate(names):
            row=dict(a=aa[j],b=b[j],interaction=slope[j],mid=aa[j]*b[j],mediated=aa[j]*slope[j])
            for key,val in row.items():
                values[k+"."+label+"."+key]=float(val)
        if n>1:
            for key,val in (("mid",aa@b),("mediated",aa@slope)):
                values["joint."+label+"."+key]=float(val)
    for k in list(values):
        if ".changed." in k:
            values[k.replace(".changed.",".gap.")]=values[k]-values[k.replace(".changed.",".stable.")]
    return values


def phases(c,d,x,m,y,names):
    ans={}
    for k in ("prior","follow","conditioned"):
        w=p.precov(c,d,y,k)
        ans[k]=paths(w,d,x,m,y[:,int(k!="prior")],names)
    ans["change"]={k:v if k.endswith(".a") else v-ans["prior"][k] for k,v in ans["follow"].items()}
    return ans


def data(r):
    d,q,tr,_,_,family,*_=r.parts
    group=p.groups(family.loc[d.index[tr]])
    train=p.ex.predictors(q.loc[tr]).to_numpy(float)
    target=d.loc[tr,"fiber"].to_numpy(float)
    original=p.ex.predictors(r.t).to_numpy(float)
    cook=np.log1p(ck.codes(r.t)[ck.COOK])
    raw=np.c_[r.a.raw[r.sel,3],r.a.raw[r.sel,1],np.log1p(r.raw[r.sel]/.0001)]
    def evaluate(rng=None):
        j,=refit.indices([group],rng)
        ix,=refit.indices([r.g],rng)
        score=refit.survey_fit(train,target,original,j)
        if rng is None:
            check(np.allclose(score,r.t.x_predicted.to_numpy(float)),"external refit")
        answer={}
        for key,w in (("fiber",score),("cooked",cook)):
            i=ix[np.isfinite(w[ix])]
            x=p.io.dosage(w[i])
            c,d,y=r.c[i],r.d[i],p.scaled(r.y[i])
            z=p.io.dosage(raw[i])
            for m,features,names in (("triad",z[:,0],["triad"]),("score",z[:,1],["score"]),
                    ("parallel",z[:,2:],p.LABELS)):
                fit=phases(c,d,x,features,y,names)
                for phase,results in fit.items():
                    for label,val in results.items():
                        answer[".".join((key,phase,label))]=val
        return answer
    return evaluate


def intervals(estimate,samples):
    keys=list(estimate)
    v=np.array([[a[k] for k in keys] for a in samples])
    obs=np.asarray(list(estimate.values()))
    low,high=np.quantile(v,[.025,.975],axis=0)
    rows={k:dict(beta=float(obs[j]),ci=[float(low[j]),float(high[j])]) for j,k in enumerate(keys)}
    # 2 exposures, 2 target endpoints, 6 measures (including joint), 4 indirect quantities.
    chosen=[k for k in keys if k.split(".")[1] in ("change","conditioned") and
            (k.endswith(".mid") or k.endswith(".gap.mediated"))]
    check(len(chosen)==96,"path grid")
    idx=[keys.index(k) for k in chosen]
    rows.update(st.summarize(v[:,idx],obs[idx],chosen))
    return rows


def main():
    p.prepare()
    p.result("pe_taxa")
    p.result("pe_cooked")
    r=p.cohort()
    evaluate=data(r)
    pt=evaluate()
    x=p.io.dosage(r.t.x_predicted.to_numpy(float))
    z=p.io.dosage(r.a.raw[r.sel,3])
    confirm=st.single(r.c,x,r.d,z,r.dy,r.g)[0]
    check(np.isclose(pt["fiber.change.triad.gap.interaction"],confirm["gap"]["beta"],atol=1.e-9),
          "complete sample rescaling")
    print("START",len(pt),flush=True)
    samples=[]
    for j in range(DRAWS):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,j]))
        samples.append(evaluate(rng))
        if (j+1)%400==0:
            print("DRAW",j+1,flush=True)
    rows=intervals(pt,samples)
    for key in ("fiber","cooked"):
        for m in ("triad","score",*p.LABELS,"joint"):
            for h in ("stable","changed","gap"):
                lead=key+".change."+m+"."+h
                print("PATH",key,m,h,p.nums(*[pt[lead+"."+k] for k in ("a","b","interaction")
                    if lead+"."+k in pt],*[x for name in ("mid","mediated") for x in
                    [pt[lead+"."+name],*rows[lead+"."+name]["ci"]]]))
            for phase in ("prior","follow","conditioned"):
                label=key+"."+phase+"."+m+"."
                print("TIME",key,m,phase,p.nums(*[pt[label+h+".mid"] for h in ("stable","changed","gap")],
                    *rows[label+"gap.mid"]["ci"],pt[label+"gap.mediated"],*rows[label+"gap.mediated"]["ci"]))
    for tag in ("ci","sim"):
        hits=[k for k,r in rows.items() if "sim" in r and r[tag][0]*r[tag][1]>0]
        print("EXCLUDES",tag,len(hits),hits)
    p.write(__file__,dict(rows=rows,draws=DRAWS,seed=SEED),["pe_taxa","pe_cooked"])


if __name__=="__main__":
    main()
