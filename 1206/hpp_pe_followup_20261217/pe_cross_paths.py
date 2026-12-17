"""Separate the pair of candidate roles within one stool.

For each ordered pair (Z,M) estimate diet-to-M and M-to-PE slopes at Z=0
and how each changes with Z, allowing history-specific slopes. Average the
second slope symmetrically over food levels. No temporal order between Z
and M is inferred, and neither their products nor differences are causal.
"""
from itertools import permutations
import pe_core as p
import pe_stats as st
import pe_lipids as lip
import pe_signature as sig
import pe_transport as tr
import pe_paths as path
import serum_refit as boot
import numpy as np
from inventory import check

SEED=961471
DRAWS=1999
PAIRS=tuple(permutations(range(3),2))
PARAM=("no_mid","yes_mid","mid_gap","no_modifier","yes_modifier","difference")


def first(c,x,d,m):
    q=p.orthogonal(np.c_[c,d])
    def one(k):
        v=np.c_[sig.lower(x,m[:,k],d),m]
        v-=q@(q.T@v)
        return path.solve(v[:,:6],v[:,6:])
    a=[one(k) for k in range(3)]
    return {(k,j):a[k][:,j] for k,j in PAIRS}


def combine(a,b):
    out={}
    for i,label in enumerate(("no","yes")):
        ax,az=a[0]+i*a[3],a[2]+i*a[5]
        by,bz=b[6]+i*b[8],b[7]+i*b[9]
        # (product at +1 SD - product at -1 SD)/2 = ax*bz + az*by.
        terms=dict(a=ax,az=az,b=by,bz=bz,mid=ax*by,modifier=ax*bz+az*by)
        out.update({label+"_"+k:float(v) for k,v in terms.items()})
    out.update(mid_gap=out["yes_mid"]-out["no_mid"],
        difference=out["yes_modifier"]-out["no_modifier"],adjusted=float(b[5]))
    return out


def fit(c,x,d,markers,y,a):
    q=p.orthogonal(np.c_[c,d])
    out={}
    for k,j in PAIRS:
        z,m=markers[:,k],markers[:,j]
        v=np.c_[sig.lower(x,z,d),m,z*m,d*m,d*z*m,x*m,d*x*m,y]
        v-=q@(q.T@v)
        b=path.solve(v[:,:-1],v[:,-1])
        r=combine(a[k,j],b)
        r["reduced"]=float(path.solve(v[:,:6],v[:,-1])[5])
        prefix=p.LABELS[k]+"."+p.LABELS[j]+"."
        out.update({prefix+t:u for t,u in r.items()})
    return out


def evaluate(s,t,rng=None):
    i,=boot.indices([s["g"]],rng)
    j,=boot.indices([t["g"]],rng)
    out={}
    def insert(label,row):
        out.update({label+"."+k:v for k,v in row.items()})
    for mode in tr.MODES:
        a,b=tr.inputs(tr.select(s,i),tr.select(t,j),mode)
        u,w=tr.pair(a["m"][:,1:],b["m"][:,1:])
        d=b["d"]
        if mode=="cooked":
            x,z=tr.pair(a["q"][:,0],b["q"][:,0])
            xx=p.io.dosage(b["q"][:,0])
            m=p.io.dosage(b["m"][:,1:])
            for tag,key in (("PE","y"),("363","molecule")):
                check(np.isfinite(b[key]).all(),"same endpoint rows")
                pair=p.scaled(b[key])
                for phase in ("change","conditioned"):
                    c=p.precov(b["host"],d,pair,phase)
                    y=p.series(pair)[phase]
                    insert(tag+"_"+phase,fit(c,xx,d,m,y,first(c,xx,d,m)))
        else:
            x=p.io.dosage(a["x"])
            _,z=tr.predict(a,b,u,w,x)
        slopes=first(a["c"],x,a["d"],u)
        insert(mode,fit(b["full"],z,d,w,p.scaled(b["y"])[:,1],slopes))
    return out


def main():
    p.prepare()
    p.result("pe_transport")
    p.result("pe_signature")
    old=p.result("pe_hot_markers")["rows"]
    r=p.cohort()
    s,t=tr.get(r)
    t.update(host=r.c,molecule=lip.panels(r)["pe_36:3"])
    point=evaluate(s,t)
    for phase in ("change","conditioned"):
        for label,target in (("PE","PE"),("363","pe_36:3")):
            ref=old["form."+target+"."+phase]
            for k,j in PAIRS:
                key=".".join((label+"_"+phase,p.LABELS[k],p.LABELS[j],"reduced"))
                check(np.isclose(point[key],ref[p.LABELS[k]]["beta"]),"reduced interaction")
    keys=[k for k in point if k.split(".")[-1] in PARAM]
    check(len(keys)==6*6*len(PARAM),"family")
    print("START",len(s["g"]),len(t["g"]),len(keys),flush=True)
    draws=np.empty((DRAWS,len(keys)))
    for n in range(DRAWS):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,n]))
        a=evaluate(s,t,rng)
        draws[n]=[a[k] for k in keys]
        if (n+1)%400==0:
            print("DRAW",n+1,flush=True)
    rows=st.summarize(draws,np.array([point[k] for k in keys]),keys)
    for k in ("ci","sim"):
        print("EXCLUDES",k,sum(r[k][0]*r[k][1]>0 for r in rows.values()))
    for k,v in rows.items():
        if (v["ci"][0]*v["ci"][1]>0 or (k.endswith((".mid_gap",".difference"))
            and (".rectale.adolescentis." in k or ".adolescentis.rectale." in k))):
            print("PATH",k,p.nums(v["beta"],*v["ci"],*v["sim"]))
        if ".rectale.adolescentis.difference" in k:
            print("PAIR",k.split(".")[0],p.nums(*[point[k.rsplit(".",1)[0]+"."+a]
                for a in ("reduced","adjusted","no_a","no_az","no_b","no_bz",
                         "yes_a","yes_az","yes_b","yes_bz")]))
    p.write(__file__,dict(point=point,rows=rows,seed=SEED,draws=DRAWS),
        ["pe_transport","pe_signature","pe_hot_markers"])


if __name__=="__main__":
    main()
