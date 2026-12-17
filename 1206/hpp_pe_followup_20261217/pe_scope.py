"""Multiplicity stress test for the history-by-food-by-gut interaction.

Retain overlapping analyses, including repeated rows, when counting tests.
Pool the main new screening grids and then add the earlier lipid and class
screens. This is a sensitivity analysis, not an exhaustive enumeration of
all choices, laboratory outcomes or hypotheses an investigator could make.
"""
import pe_core as p
from inventory import check


def taxes(data):
    tests={}
    for time,table in data["single"].items():
        for k,v in table.items():
            tests["single."+time+"."+k]=v["gap"]
    for key,table in data["joint"].items():
        for k,v in table.items():
            if isinstance(v,dict) and "gap" in v:
                tests[key+"."+k]=v["gap"]
    check(len(tests)==data["n"],"microbial grid")
    return tests


def grid():
    a=p.result("pe_taxa")["table"]
    b=p.result("pe_cooked")["grid"]
    c=p.result("pe_generalization")["scan"]
    d=p.result("pe_preparation")["rows"]
    e=p.result("pe_lipids")["rows"]
    f=p.result("pe_hot_markers")["rows"]
    return dict(taxa=taxes(a),survey={k:v["gap"] for k,v in b.items()},
        search=c,preparation={k+"."+phase:v[phase]["gap"] for k,v in d.items()
                   for phase in ("change","conditioned")},lipids=e,
        single={k+"."+n:v[n] for k,v in f.items() for n in ("triad",*p.LABELS)},
        parallel={k+"."+n:v["joint"][n]["gap"] for k,v in f.items() for n in p.LABELS})


def pool(data,earlier):
    keys=[group+"."+k for group,table in data.items() for k in table]
    sample=[r["p"] for table in data.values() for r in table.values()]
    check(len(set(keys))==len(keys),"test labels")
    first=p.adjusted(sample)
    alltests=p.adjusted(sample+earlier)
    return {k:dict(p=float(a),grid=float(b),expanded=float(c))
             for k,a,b,c in zip(keys,sample,first,alltests[:len(keys)],strict=True)}


def main():
    p.prepare()
    prev=p.io.result("history_panel")
    classes=p.io.result("class_shift")
    raw=[v["p"] for a in prev["models"].values() for v in a["rows"]]
    panel=[v["gap"]["p"] for v in classes["rows"].values()]
    check(len(raw)==prev["total"] and len(panel)*2==classes["tests"],"prior family")
    g=grid()
    sizes={group:len(v) for group,v in g.items()}
    out=pool(g,raw+panel)
    print("SCOPE",sizes,len(out),len(raw),len(panel),len(raw)+len(panel)+len(out))
    for field in ("grid","expanded"):
        print("HITS",field,sum(w[field]<.05 for w in out.values()))
    for k,v in sorted(out.items(),key=lambda a:a[1]["p"]):
        if v["grid"]<=.20 or k in ("single.form.PE.change.triad","single.item.PE.change.triad",
                "single.union.PE.change.triad","search.form.estimate.triad.change",
                "taxa.change.three.rectale"):
            print("HOLM",k,p.nums(v["p"],v["grid"],v["expanded"]))
    p.write(__file__,dict(rows=out,sizes=sizes,previous=[len(raw),len(panel)]),
        ["pe_taxa","pe_cooked","pe_generalization","pe_preparation","pe_lipids","pe_hot_markers"])


if __name__=="__main__":
    main()
