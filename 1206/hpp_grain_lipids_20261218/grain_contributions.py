"""Separate the slope per gram from the contribution of each food group.

For the original three panels let all covariate and total-grain slopes
vary by panel. Share only the contrasts within grain across panels. This
recovers each panel's original broad regression exactly even for sparse
subgroups in the smallest panel. Its inverse-variance weights are frozen.
Single-panel results are unrestricted and must reproduce grain_seventeen.
Resample whole households and recompute both regressions and projections.
"""
import gbase as g
import gfood as f
import gcohort as h
import gfiner as d
import glabels as l
import gsplit as s
from gbase import check,p
from serum_intervals import resampler
import numpy as np

DRAWS=2999
SEED=678213
# One split per parent, no overlap. Decide support without inspecting taxa.
SPLITS=("flat.pita","roll.white","other_bread.white","whole_loaf.whole",
        "whole_form.pita","rice.brown","pasta.spaghetti","bulgur.couscous",
        "potato.sweet","cereal_other.fiber_cereal")


def refinement(inputs):
    use=[]
    for label in SPLITS:
        ix=l.NAMES.index(label.split(".")[0])+1
        part=np.concatenate([a[label] for _,a in inputs])
        other=np.concatenate([x[:,ix] for x,_ in inputs])-part
        check(other.min()>-1.e-7,"nested diary density")
        if min((part>1.e-8).sum(),(other>1.e-8).sum())>=d.THRESHOLD:
            use.append(label)
    names=list(l.NAMES)
    out=[]
    for x,a in inputs:
        q=x.copy()
        for label in use:
            j=l.NAMES.index(label.split(".")[0])+1
            q[:,j]-=a[label]
        w=np.column_stack([q[:,:-3],*[a[label] for label in use],q[:,-3:]])
        check(np.allclose(s.pooled(w),s.pooled(x)),"unchanged total")
        out.append(w)
    for label in use:
        key=label.split(".")[0]
        names[names.index(key)]=key+".rest"
    return tuple(names+use),out


def partial(c,x,logs):
    z,food=s.replace(x)
    q=p.orthogonal(np.c_[c,z])
    both=np.c_[food,p.io.dosage(logs)]
    u=both-q@(q.T@both)
    w=u[:,:-2].sum(1)
    if w@w<1.e-10:
        return
    a=w@u/(w@w)
    return u-w[:,None]*a,a[:-2],a[-2:]


def estimates(blocks,weight):
    if any(x is None for x in blocks):
        return
    u,projection,total=map(np.vstack,zip(*blocks))
    check(weight.shape==total.shape and np.allclose(weight.sum(0),1),"panel weights")
    # Last food is the reference. The projection below is invariant to it.
    coef,_,rank,_=np.linalg.lstsq(u[:,:-3],u[:,-2:],rcond=1.e-9)
    if rank<coef.shape[0]:
        return
    delta=np.vstack([coef,np.zeros(2)])
    offset=total-projection@delta
    slope=delta[None,:,:]+offset[:,None,:]
    parts=projection[:,:,None]*slope
    check(np.allclose(parts.sum(1),total,atol=1.e-8),"panel contributions")
    return (weight[:,None,:]*parts).sum(0),(weight[:,None,:]*slope).sum(0)


def bounds(point,boot):
    # Simultaneous band over every pairwise difference for both taxa,
    # conditional on this population and partition. Rank fractions describe
    # resampling stability only. They are not posterior probabilities.
    k=len(point)
    a,b=np.triu_indices(k,1)
    ref=point[a]-point[b]
    diff=boot[:,a]-boot[:,b]
    se=diff.std(axis=0,ddof=1)
    check(np.all(se>1.e-12),"contrast support")
    crit=float(np.quantile(np.max(np.abs((diff-ref)/se),axis=(1,2)),.95))
    lo,hi=ref-crit*se,ref+crit*se
    first=np.argsort(-boot,axis=1,kind="stable")
    rank=np.argsort(first,axis=1,kind="stable")+1
    wins=np.zeros_like(point,dtype=int)
    losses=wins.copy()
    np.add.at(wins,a,(lo>0).astype(int))
    np.add.at(wins,b,(hi<0).astype(int))
    np.add.at(losses,b,(lo>0).astype(int))
    np.add.at(losses,a,(hi<0).astype(int))
    return crit,rank,wins,losses


def summarize(names,point,slope,boot):
    lo,hi=np.quantile(boot,[.025,.975],axis=0)
    crit,rank,wins,losses=bounds(point,boot)
    out={}
    for j,k in enumerate(g.SPECIES):
        rows={}
        for i,name in enumerate(names):
            rows[name]=dict(part=float(point[i,j]),ci=[float(lo[i,j]),float(hi[i,j])],
                per_gram=float(slope[i,j]),top=float(np.mean(rank[:,i,j]==1)),
                top3=float(np.mean(rank[:,i,j]<=3)),min_rank=1+int(losses[i,j]),
                max_rank=len(names)-int(wins[i,j]))
        out[k]=rows
    return dict(draws=DRAWS,valid=len(boot),critical=crit,rows=out)


def study(tag,panels,xs,names,seed,reference=None,weights=None):
    if weights is None:
        check(len(xs)==len(panels)==1,"single sample")
        weights=np.ones((1,2))
    fns=[resampler(gid) for _,_,gid in panels]
    def go(index):
        return estimates([partial(c[i],x[i],m[i]) for i,x,(c,m,_) in zip(index,xs,panels)],weights)
    indices=[np.arange(len(x)) for x in xs]
    point,slope=go(indices)
    if reference is not None:
        for j,k in enumerate(g.SPECIES):
            ref=reference[k]["swap"]
            check(np.allclose(point[:,j],[ref[x]["part"] for x in names]) and
                  np.allclose(slope[:,j],[ref[x]["beta"] for x in names]),"exact 17-part fit")
    rng=np.random.default_rng(seed)
    sims=[]
    for i in range(DRAWS):
        r=go([v(rng) for v in fns])
        if r is not None:
            sims.append(r[0])
        if (i+1)%1000==0:
            print("DRAW",tag,i+1,flush=True)
    check(len(sims)>=.98*DRAWS,"resampling support")
    out=summarize(names,point,slope,np.stack(sims))
    out.update(n=sum(map(len,xs)),total=point.sum(0).tolist(),seed=seed)
    for k,row in out["rows"].items():
        print("SET",tag,k,out["n"],len(names),len(sims),g.show(*out["total"],out["critical"]))
        best=sorted(row,key=lambda key:-row[key]["part"])[:6]
        for key in best:
            w=row[key]
            print("PART",tag,k,key,g.show(w["part"],*w["ci"],w["top"],w["top3"],
                  w["per_gram"]),w["min_rank"],w["max_rank"],flush=True)
    return out


def main():
    g.prepare()
    five=g.result("grain_five")
    baseline=g.result("grain_seventeen")["rows"]
    g.result("grain_finer")
    panels=[]
    weight=[]
    splits=[]
    for tag,t,days,when,family,raw in g.panel.panels(p.cohort()):
        c,gid,old,m,info=g.panel.build(t,days,when,family,raw)
        w=five["samples"][tag]
        weight.append([w[k]["broad"]["se"]**-2 for k in g.SPECIES])
        x,sub=d.detail(t,days,f.read_events(t,days))
        check(np.allclose(s.pooled(x),old),"base partition")
        panels.append((c,m[:,[2,1]],gid))
        splits.append((x,sub))
    w=np.array(weight)
    w=w/w.sum(0)
    out={}
    out["original"]=study("original",panels,[x for x,_ in splits],l.NAMES,SEED,weights=w)
    names,full=refinement(splits)
    out["original_fine"]=study("original_fine",panels,full,names,SEED,weights=w)
    for row in out.values():
        check(np.allclose(row["total"],[five["parts"][k]["overall"] for k in g.SPECIES]),
              "original pooled slope")
    for tag,t,gid,c,days,m,raw,taxa in h.family_panels():
        x1,sub=d.detail(t,days[-1],h.load(t,days[-1]))
        if tag=="independent":
            panel=[(c,m[0],gid)]
            out[tag]=study(tag,panel,[x1],l.NAMES,SEED+1,baseline[tag])
            names,full=refinement([(x1,sub)])
            out["baseline_fine"]=study("baseline_fine",panel,full,names,SEED+1)
            check(np.allclose(out[tag]["total"],out["baseline_fine"]["total"]),"baseline total")
        else:
            x0=l.build(t,days[0],h.load(t,days[0]))[0]
            z=np.c_[c,x0,p.io.dosage(m[0])]
            out["recent"]=study("recent",[(z,m[1],gid)],[x1],l.NAMES,SEED+2,baseline["recent"])
            out["delta"]=study("delta",[(c,m[1]-m[0],gid)],[x1-x0],l.NAMES,SEED+2,baseline["delta"])
    g.write(__file__,out,["grain_five","grain_seventeen","grain_finer"])


if __name__=="__main__":
    main()
