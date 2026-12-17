"""Preselected later levels, paired references and chronological contrasts.

Simple slopes are at the empirical lower and upper quartiles of each
marker. The product estimates modification in SD(Y) per SD(X) per SD(M).
A prior blood draw in the serum study follows the dietary questionnaire.
Conditioning on that measurement changes the question being estimated.
"""
import study_io as io
import panels as pa
import interaction_stats as st
import numpy as np
from paths import many,orthogonal
from inventory import check

DRAWS = 9999
SEED = 173317
LEVELS = ("serum","later")
PAIRS = ("serum","stool")
SETTINGS = ("linear","curved","alternate","joint")


def run_one(a):
    x,*mod = io.dosage(a.raw).T
    g = a.groups
    alt = "full" if a.primary=="basic" else "basic"
    rows = {}
    unmodified = {}
    for label in SETTINGS:
        design = alt if label=="alternate" else a.primary
        panel = {name:{} for name in io.MARKERS}
        for time,(c,y) in a.series(design).items():
            core = label=="linear"
            if core:
                unmodified[time] = float(many(orthogonal(c),x,mod[0],y,g)["ab"][0])
            for j,(m,key) in enumerate(zip(mod,io.MARKERS)):
                adjust=c
                if label=="curved":
                    adjust=np.column_stack([c,x*x,m*m])
                elif label=="joint":
                    others = [v for k,v in enumerate(mod) if k!=j]
                    adjust=np.column_stack([c,*others,*[x*v for v in others]])
                # In joint fits other modifiers are fixed at zero.
                panel[key][time] = st.product(adjust,x,m,y,g,seed=SEED,
                                               draws=DRAWS if core else 0)
        for v in panel.values():
            st.check_clock(v)
        rows[label]=panel
    return dict(n=len(g),nf=a.nf,model=a.primary,sd=float(io.clipped(a.raw[:,0]).std(ddof=1)),
                original=unmodified,rows=rows)


def review(tables):
    primary,expanded,grid = [],[],[]
    for k,info in tables.items():
        for spec,panel in info["rows"].items():
            for marker,row in panel.items():
                grid.extend(row.values())
                if spec!="linear":
                    continue
                if k in LEVELS:
                    primary.append(row["follow"])
                    expanded.append(row["follow"])
                if k in PAIRS:
                    expanded.extend(row[z] for z in ("conditioned","change"))
    check(len(primary)==6 and len(expanded)==18, "planned contrasts")
    return {key:[len(x),int(st.correct(x,key))] for key,x in
            (("H6",primary),("H18",expanded),("H_all",grid))}


def main():
    io.preflight()
    lock = io.result("schedule_check")
    out = {}
    for panel in pa.all_panels():
        name = panel.label
        count=lock[{"stool":"paired","diary":"prediary"}.get(name,name)]
        check(len(panel.groups)==count["n"] and panel.nf==count["families"], "schedule replay")
        out[name]=v=run_one(panel)
        print("CONTROL",name,v["n"],v["nf"],v["model"],"SD %.4f"%v["sd"],
              *[k+"=%.6f"%z for k,z in v["original"].items()],flush=True)
    check(np.isclose(out["serum"]["original"]["follow"],.10625,atol=.00001) and
          np.isclose(out["later"]["original"]["follow"],-.0354,atol=.00006),"original mediation")
    tests = review(out)
    print("FAMILIES",tests)
    for name,v in out.items():
        print(name,"beta CI p wild Holm6 Holm18 slopes25/75")
        for marker,times in v["rows"]["linear"].items():
            for lab,r in times.items():
                print(marker,lab,"%+.5f [%+.5f,%+.5f] %.5g %.5g %.5g %.5g %+.5f %+.5f"%(
                      r["beta"],*r["ci"],r["p"],r["score_p"],r.get("H6",1),r.get("H18",1),
                      r["low"]["beta"],r["high"]["beta"]))
    io.save(__file__,dict(tests=tests,tables=out,seed=SEED),
            ["panels.py","interaction_stats.py"],["schedule_check"])


if __name__=="__main__":
    main()
