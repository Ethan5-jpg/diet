"""Refit the common marker and survey/assay directions with cluster draws.

The holdout rules, selected features of the lipid endpoint, chronological
cohorts, original covariate columns and outcome definitions are frozen.
Recompute exposure/stool scaling. For serum also relearn assay transforms.
Keep all nested DXA time subsets synchronized across family replicates.
"""
import time
import study_io as io
import decompose as de
import panels as pa
import numpy as np
import pandas as pd
import serum_refit as h
import resampling as rr
from inventory import FAM, check
from scores import confounders, EPS

DRAWS = 1999
SEED = 184907
FOCUS = ("product","shannon_product","three_product","mediated_int","shannon_gap","three_gap")


def evaluate(c,v,y,past):
    out = {}
    labels = ["follow"] if y.shape[1]==1 else ["prior","follow","change"]
    values = y if len(labels)==1 else np.c_[y,y[:,1]-y[:,0]]
    blocks = de.calc(c,v,values)
    if len(labels)>1:
        cond = de.calc(np.column_stack([c,past]),v,y[:,1:])
        blocks.extend(cond)
        labels.append("conditioned")
        for k in FOCUS:
            check(abs(blocks[2][k]-blocks[1][k]+blocks[0][k])<1.e-7,"paired interaction identity")
    for name,row in zip(labels,blocks,strict=True):
        out.update({name+"."+k:v for k,v in row.items()})
    return out


def serum_data():
    groups,survey,train,fold,serum,g,_,ref = h.prepare()
    panel,v,(t,*_),_ = pa.serum()
    prior = t.loc[pa.sf.selected(t)]
    keep = pa.iv.strict(prior).to_numpy(bool)
    check(v.index.equals(prior.index[keep]),"paired serum alignment")
    def one(rng):
        iq,im = h.indices(groups,rng)
        it, = h.indices([panel.groups],rng)
        x = h.survey_fit(*survey,iq)
        oof,m = h.j.project(train,fold,im,len(g))
        y,flat = h.serum_fit(*serum,im,train[-1][:,0],oof)
        if rng is None:
            check(np.allclose(ref,np.column_stack([x,m,y]),atol=1.e-7),"survey/microbe/assay replay")
        raw = np.column_stack([x[keep],m[keep],panel.raw[:,2:]])
        v0 = io.dosage(raw[it])
        ys = pa.sf.scaled(y[keep][it])
        out = {}
        for name in ("basic","full"):
            c = panel.controls[name][it]
            rows = evaluate(c,v0,ys,ys[:,:1])
            # The earlier serum measurement is between X and M.
            levels = pa.iv.randomized(c,v0[:,0],ys[:,0],v0[:,1],ys[:,1],True)
            lo,hi = levels["indirect_low"],levels["indirect_high"]
            rows.update(integrated_low=lo,integrated_high=hi,integrated_gap=hi-lo)
            out.update({"serum."+name+"."+k:v for k,v in rows.items()})
        return out
    return one


def dxa_data():
    d,cal,tr,ev,ab,_ = pa.f.input_data()
    parts = []
    for ref in ("","stool","diary"):
        panel,t,*_ = pa.dxa(d,cal,ref)
        if not ref:
            test = t
            families = panel.groups
        lookup = t.index.get_indexer(test.index)
        check((lookup>=0).sum()==len(t), "nested scans")
        parts.append((lookup,panel))
    dev = d.loc[tr]
    check(not set(dev[FAM])&set(test[FAM]),"training family in test")
    groups = pd.factorize(dev[FAM])[0]
    logs = np.ascontiguousarray(np.log(np.vstack([ab[tr],ab[d.index.get_indexer(test.index)]])+EPS).T)
    obs = np.ascontiguousarray((ab[tr]>0).T,dtype=np.float32)
    train = logs,obs,confounders(dev,np.ones(len(dev),bool)),dev[["fiber"]].to_numpy(float)
    def one(rng):
        im, = h.indices([groups],rng)
        it, = h.indices([families],rng)
        m = rr.ridge(*train,im,len(dev)+np.arange(len(test)))[0][:,0]
        if rng is None:
            check(np.allclose(m,test.m_fwd),"diary score replay")
        out = {}
        for lookup,panel in parts:
            sel = it[lookup[it]>=0]
            ix = lookup[sel]
            v = panel.raw[ix].copy()
            v[:,1]=m[sel]
            rows = evaluate(panel.controls["full"][ix],io.dosage(v),panel.y[ix],panel.past[ix])
            out.update({panel.label+".full."+k:z for k,z in rows.items()})
        return out
    return one


def run(entry,serum):
    io.preflight()
    previous = io.result("primary")["tables"]
    one = serum_data() if serum else dxa_data()
    start = time.monotonic()
    point = one(None)
    for key,value in point.items():
        name,model,*terms = key.split(".")
        if len(terms)==2 and terms[1] in FOCUS[:3]:
            v = previous[name]
            tag = "linear" if model==v["model"] else "alternate"
            r = v["rows"][tag][io.MARKERS[FOCUS.index(terms[1])]][terms[0]]
            check(np.isclose(value,r["beta"],atol=1.e-7),"initial interaction "+key)
    focus = [k for k in point if k.split(".")[-1] in FOCUS+("integrated_gap",)
             and ".prior." not in k and not k.startswith("diary.")]
    print("START",len(point),len(focus),DRAWS,flush=True)
    samples = []
    for rep in range(1,DRAWS+1):
        rng = np.random.default_rng(np.random.SeedSequence([SEED,int(serum),rep]))
        vals = one(rng)
        check(list(point)==list(vals),"column order")
        samples.append(vals)
        if rep in (1,10,DRAWS) or rep%200==0:
            print("DRAW",rep,round(time.monotonic()-start,1),flush=True)
    data = de.summary(point,samples,focus)
    for name,r in data["rows"].items():
        if name in focus and (".follow." in name or name.endswith("integrated_gap")):
            print(name,"%+.5f [%+.5f,%+.5f] sim [%+.5f,%+.5f]"%(r["value"],*r["ci"],*r["sim"]))
    io.save(entry,dict(seed=SEED,**data),["panels.py","refit_joint.py","decompose.py"],["primary"])
