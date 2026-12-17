"""Use an identical lipid and exposure grid under three covariate specifications.

For each synchronized set of household signs, keep the maximum over each
8,956-column score table and then over all three. Report adjusted probabilities
per model and over the union. These are overlapping models in a selected cohort,
not three independent experiments. Conditioning on coverage is diagnostic.
"""
import gbase as g
import gassay as u
import gserum as a
import gproxy as z
import gsets as b
import grain_calibrated as cal
import grain_precision as mc
import grain_specificity as spec
from gbase import check
import numpy as np

INTEREST=("proxy_allgrain|cer_d18:1/c26:0|B","bread|cer_d18:1/c26:0|B",
          "recipe|bread|pce_38:5|E","bread|pce_38:5|E","flakes|pc_40:8|E",
          "proxy_cereal_other|pc_40:8|E","proxy_granola|tag_43:1|E",
          "proxy_granola|tag_60:11|E","recipe|bread|fa_18:1|E")


def grid(v,blocks,labels):
    pieces=[]
    names=[]
    for prefix,ys,keys in blocks:
        m,n=b.score_table(v,ys,keys,True)
        pieces.append(m)
        names.extend(prefix+k for k in n)
    check(len(names)==len(labels) and set(names)==set(labels),"locked family")
    mat=np.hstack(pieces)
    check(np.allclose((mat*mat).sum(0),1.),"normalized restricted scores")
    return names,mat


def main():
    g.prepare()
    ref=g.result("grain_precision")["rows"]
    basic=g.result("grain_serum")
    prior=g.result("grain_validate")
    proxy=g.result("grain_calibrated")["grid"]
    raw=g.result("grain_assay")["strict"]["screen"]
    g.result("grain_calendar")
    v=a.inputs()
    t,q,h,_,obs=z.donor()
    check(not set(t[g.FAM])&set(v["family"]),"panel separation")
    v["x"]=v["x"].join(cal.learn(q,h,obs,v["t"],prior["info"]))
    vals=u.stored(v,u.fields())[0]
    blocks=(("",vals,list(raw["rows"])+list(proxy["stored"]["rows"])),
            ("recipe|",v["molecules"],list(basic["molecules"]["rows"])),
            ("classes|",v["classes"],list(basic["classes"]["rows"])+list(proxy["class"]["rows"])))
    season=spec.season(v["t"])
    coverage=np.isfinite(np.stack(list(vals.values()),axis=2)).sum(2)
    base=v["c"]
    target={}
    maxima={}
    for tag,c in (("original",base),("dates",np.c_[base,season]),("both",np.c_[base,season,coverage])):
        names,mat=grid(dict(v,c=c),blocks,ref)
        if target:
            check(names==labels,"same score order")
        labels=names
        target[tag]=mat.sum(0)**2
        # Same seed, rows, and chunk size produce identical signs per family.
        maxima[tag]=mc.maximum(mat,1,mc.SEED,mc.DRAWS)[:,1]
        print("GRID",tag,len(labels),flush=True)
    merged=np.maximum.reduce(list(maxima.values()))
    out={}
    for tag,stat in target.items():
        per=b.tail(maxima[tag],stat)
        union=b.tail(merged,stat)
        check(np.all(union>=per),"union")
        if tag=="original":
            check(np.allclose(per,[ref[k]["p"] for k in labels],rtol=0.,atol=1.e-12),"original scores")
        rows={key:dict(p=float(per[j]),union=float(union[j]),score2=float(stat[j]))
              for j,key in enumerate(labels)}
        out[tag]=rows
        print("PASSING",tag,int((per<.05).sum()),int((union<.05).sum()))
        for k in dict.fromkeys([labels[i] for i in np.argsort(-stat)[:3]]+list(INTEREST)):
            w=rows[k]
            print("MAX",tag,k,g.show(w["p"],w["union"],w["score2"]))
    g.write(__file__,dict(rows=out,seed=mc.SEED,draws=mc.DRAWS),
            ["grain_precision","grain_serum","grain_validate","grain_calibrated","grain_assay","grain_calendar"])


if __name__=="__main__":
    main()
