"""Stored intensities and expanded coverage without earlier score threshold.

Repeat the molecular analysis without discovery clipping. Use every assay
identified by the instrument dictionary. For all ordered pairs relax only
the relative timing of the report vs the first blood and score completeness.
Continue to require both report and first blood before stool.
"""
import gbase as g
import gserum as a
import gfocal as f
import gassay as u
from gbase import check
import numpy as np


def main():
    g.prepare()
    meta=g.result("grain_focus")["meta"]
    check(meta["sha"]==g.sha(g.raw("lipid").parent/"metadata/serum_lipidomics_data_dictionary.csv"),"metadata")
    v=a.inputs()
    keys=u.fields()
    check(set(v["molecules"])<=set(keys),"lipid coverage")
    w=u.expanded(v)
    check(w["t"].question.lt(w["t"].gut_date).all() and w["t"].y0.lt(w["t"].gut_date).all(),"order")
    out={}
    cases={**f.CASES,"oat":("oatmeal","tag_54:1")}
    for pop,panel in [("strict",v),("ordered",w)]:
        vals,cover=u.stored(panel,keys)
        count=len(set(vals)-set(v["molecules"]))
        print("PANEL",pop,len(panel["t"]),len(keys),len(vals),count,flush=True)
        focused={}
        for tag,(k,lipid) in cases.items():
            focused[tag]={}
            for stage in ("conditioned","all","delta"):
                z=u.individual(panel,k,vals[lipid],stage)
                focused[tag][stage]=z
                if z:
                    t="B" if tag=="oat" else "E"
                    print("VAR",pop,stage,tag,z["n"],g.show(z["a"][t]["beta"],z["a"][t]["p"],
                        z["b"][t]["beta"],z["b"][t]["p"],z["a"][t]["ab"],
                        z["modify"][t]["beta"],z["modify"][t]["p"]))
        print("GRID",pop,flush=True)
        results=a.screen(panel,vals)
        out[pop]=dict(n=len(panel["t"]),nf=int(panel["t"][g.FAM].nunique()),added=count,
                      coverage=cover,cases=focused,screen=results)
    g.write(__file__,out,["grain_focus"])


if __name__=="__main__":
    main()
