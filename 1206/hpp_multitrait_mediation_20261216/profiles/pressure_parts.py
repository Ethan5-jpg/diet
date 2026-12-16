"""Which blood-pressure examination measurements carry the projected association?

Split the full pressure profile by instrument fields, preserving the SD scale
of the complete profile. Record clipping as a separate remainder. Relearn the
BP-only and pulse-only outcomes on the original discovery subjects, then
compare unweighted posture averages. Use ECG and sleep as separate cross-checks
on their own eligible participants. All analyses reuse the evaluation groups.
    python -B profiles/pressure_parts.py
"""
import os
from pathlib import Path
import sweep as s
import attenuation as a
import numpy as np
import pandas as pd
from paths import adjusted, orthogonal, zscore, clipped, many, grouped
from inventory import WORK, FAM, check, sha, write
from scores import confounders
from panel_ranks.ranks import gap_bounds

OUT=WORK/"pressure_parts"
DIETS=("upf","fiber")
VALUES=("systolic","diastolic","pulse_rate")
ALIAS=("sbp","dbp","pulse")
POSTURES=("lying","sitting","sitting_second","standing_one_min","standing_three_min")
OTHER=("ecg:hr_bpm","sleep:heart_rate_mean_during_sleep")
LABELS=("full","BP_refit","pulse_refit",*ALIAS,"rise_sbp","rise_dbp","rise_pulse")
PARTS=(*ALIAS,"clip")
CONTRASTS=(*PARTS,"pulse_minus_BP","refit_minus","refit_plus")
SIZE=len(DIETS)*len(s.MODEL)*(len(LABELS)+len(OTHER))


def indices(names):
    idx=[]
    for title,value in zip(ALIAS,VALUES,strict=True):
        fields=["pressure:"+post+"_blood_pressure_"+value for post in POSTURES]
        idx.append([names.index(title)]+[names.index(y) for y in fields if y in names])
    check(sorted(sum(idx,[]))==list(range(len(names))) and len(names)==15,"pressure items")
    return idx


def learn(tr,raw,x,spec):
    names,limits,b,n=spec
    check(tr.role.eq("discovery").all() and tr.index.equals(raw.index),"training only")
    z,f=s.scale_apply(raw[list(names)].to_numpy(float),limits)
    take=(f>=s.MIN_FRACTION)&tr[[x,"gut_"+x]].notna().all(1).to_numpy()
    t=tr.loc[take]
    check(len(t)==n,"profile training")
    diet,m=zscore(clipped(t[[x,"gut_"+x]].to_numpy(float))).T
    c=np.column_stack([confounders(t,np.ones(n,bool)),t[s.FOLD].to_numpy(float),f[take],diet])
    check(np.allclose(s.ridge_direction(z[take],m,c),b),"replay weight")
    groups=indices(names)
    weights=np.zeros((len(names),5))
    for j,k in enumerate(groups):
        weights[k,j]=b[k]
    for j,k in enumerate([groups[0]+groups[1],groups[2]],3):
        weights[k,j]=s.ridge_direction(z[take][:,k],m,c)
    check(np.allclose(weights[:,:3].sum(1),b),"partition")
    return weights


def project(y,spec,weights):
    names,limits,b,_=spec
    raw=y[list(names)].to_numpy(float)
    z,f=s.scale_apply(raw,limits)
    keep=(f==1.)&(raw>0.).all(1)
    v=z[keep]@weights
    u=v[:,:3].sum(1)
    check(np.allclose(u,z[keep]@b),"complete profile")
    avg=[]
    rise=[]
    t=y.loc[keep]
    for label,value in zip(ALIAS,VALUES,strict=True):
        def get(post):
            return t["pressure:"+post+"_blood_pressure_"+value].to_numpy(float)
        lying=get("lying")
        stand=.5*(get(POSTURES[-2])+get(POSTURES[-1]))
        # The retained sitting variable averages two readings. Use each posture once.
        seated=t[label].to_numpy(float)
        avg.append((lying+seated+2*stand)/4.)
        rise.append(stand-lying)
    return keep,np.column_stack([u,v[:,3:],*avg,*rise]),v[:,:3]


def decomposition(q,v,parts):
    """Product contributions in SD units of the complete, clipped outcome."""
    x,m,full=v[:,:3].T
    total=parts.sum(1)
    clip=clipped(total)
    scale=clip.std(ddof=1)
    y=np.column_stack([parts,clip-total])
    y=(y-y.mean(0))/scale
    check(np.allclose(y.sum(1),full),"profile identity")
    data=np.column_stack([x,m,y])
    r=data-q@(q.T@data)
    x0,m0,y0=r[:,0],r[:,1],r[:,2:]
    xx=x0@x0
    slope=x0@m0/xx
    e=m0-slope*x0
    ee=e@e
    b=e@y0/ee
    p=slope*b
    err=y0-np.outer(x0,x0@y0/xx)-np.outer(e,b)
    u=np.outer(x0*e/xx,b)+slope*err*(e/ee)[:,None]
    u+=np.outer((x*x-full*full)/(2*(len(m)-1)),p)
    ref,inf=a.associations(q,v)
    check(abs(p.sum()-ref[2,0])<1.e-8 and np.allclose(u.sum(1),inf[2,:,0]),"component derivatives")
    def combine(v,f):
        return np.column_stack([v,v[:,2]-v[:,0]-v[:,1],f[:,2]-f[:,1],f[:,2]+f[:,1]])
    return combine(p[None,:],ref[2:3])[0],combine(u,inf[2])


def analyse(t,targets,x,cov,parts=None):
    g,ids=pd.factorize(t[FAM])
    if len(ids)<100:
        return None
    c=confounders(t,np.ones(len(t),bool))
    if cov=="extended":
        c=np.column_stack([c,s.extra(t,x)])
    q=orthogonal(c)
    v=zscore(clipped(np.column_stack([t[x],t[x+"_ordinary"],targets])))
    r=many(q,v[:,0],v[:,1],v[:,2:],g)
    est=[dict(n=len(t),families=len(ids),a=float(r["a"]),b=float(b),ab=float(p),joint=float(j))
         for b,p,j in zip(r["b"],r["ab"],r["joint"],strict=True)]
    if parts is None:
        return est,None,None
    z,h=decomposition(q,v,parts)
    u=grouped(h,g,len(ids))*np.sqrt(len(ids)/(len(ids)-1)*(len(t)-1)/(len(t)-q.shape[1]-2))
    return est,z,u


def evaluate(d,y,specs,weights,seed,reps=19999):
    check(d.index.equals(y.index) and d.role.nunique()==1 and d.role.iloc[0] in s.EVAL,"evaluation")
    valid=s.common_rows(d)
    t=d.loc[valid]
    yy=y.loc[valid]
    rows,points,deriv={},{},[]
    for x in DIETS:
        keep,values,parts=project(yy,specs["pressure",x],weights[x])
        if x==DIETS[0]:
            previous=keep
        check(np.array_equal(keep,previous),"common pressure panel")
        for cov in s.MODEL:
            stem=x+"/"+cov
            est,z,h=analyse(t.loc[keep],values,x,cov,parts)
            rows.update({stem+"/"+k:v for k,v in zip(LABELS,est,strict=True)})
            points[stem]=z
            deriv.append(h)
            for k in OTHER:
                mask=yy[k].gt(0)&np.isfinite(yy[k])
                extra=analyse(t.loc[mask],yy.loc[mask,k].to_numpy(float),x,cov)
                if extra is not None:
                    rows[stem+"/"+k]=extra[0][0]
    sd,crit=a.intervals(np.column_stack(deriv),seed,reps=reps)
    sections={}
    for (k,p),se in zip(points.items(),sd.reshape(len(points),-1),strict=True):
        ci=p[:,None]+crit*se[:,None]*[-1,1]
        sections[k]={key:dict(value=float(v),joint=r.tolist()) for key,v,r in zip(CONTRASTS,p,ci,strict=True)}
        sections[k]["refit_gap"]=gap_bounds(*ci[-2:])
    return dict(rows=rows,sections=sections,critical=crit,tests=len(sd))


def replication(groups):
    r,o=[groups[g]["rows"] for g in s.EVAL]
    z={}
    for k in sorted(set(r)&set(o)):
        ok=r[k]["a"]>0 and o[k]["a"]>0 and r[k]["b"]*o[k]["b"]>0
        p=max(r[k]["joint"],o[k]["joint"]) if ok else 1.
        z[k]=dict(ab=[r[k]["ab"],o[k]["ab"]],p=p,n=[r[k]["n"],o[k]["n"]])
    for v,h in zip(z.values(),adjusted([v["p"] for v in z.values()],size=SIZE),strict=True):
        v["holm"]=float(h)
    return z


def main():
    os.umask(0o077)
    check(not OUT.exists(),"new workspace required")
    parent=s.SAVETO/"checks.json"
    info=s.get(parent)
    check(s.check_dirs()==info["code"],"prior sweep")
    d=s.joined()
    tr=d.loc[d.role.eq("discovery")]
    y=s.training_panel(tr)
    specs=s.learn(tr,y)
    check(s.fingerprint(specs)==info["recipe"],"discovery weights")
    weights={x:learn(tr,y,x,specs["pressure",x]) for x in DIETS}
    names=specs["pressure","upf"][0]
    check(all(names==specs["pressure",x][0] for x in DIETS),"common features")
    hold,_,_=s.evaluation_scores(d)
    yy=s.assemble(hold,[*names,*OTHER])
    results={}
    for j,role in enumerate(s.EVAL):
        use=hold.role.eq(role)
        r=results[role]=evaluate(hold.loc[use],yy.loc[use],specs,weights,80734+j)
        for k,q in r["sections"].items():
            print(role,k," ".join("%s%+.4f%s"%(label,q[label]["value"],
                "*" if np.prod(q[label]["joint"])>0 else "") for label in CONTRASTS[:5]),
                "pulse vs BP [%+.4f,%+.4f]"%tuple(q["refit_gap"]))
    pairs=replication(results)
    print("PRESSURE",SIZE,len(pairs),"pass",sum(v["holm"]<.05 for v in pairs.values()))
    for k,v in pairs.items():
        if "basic" in k or v["holm"]<.05:
            print("%-46s %4d/%4d %+.5f %+.5f H%.4g"%(k,*v["n"],*v["ab"],v["holm"]))
    OUT.mkdir(mode=0o700)
    path=OUT/"estimates.json"
    write(path,dict(code=sha(Path(__file__)),parent=sha(parent),results=results,pairs=pairs,tests=SIZE))
    print("PRESSURE PARTS VERIFIED",sha(path))


if __name__=="__main__":
    main()
