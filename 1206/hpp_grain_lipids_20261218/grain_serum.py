"""Survey to two parallel taxa to repeated lipidomics, plus modification.

Use one joint pair of taxon slopes, predeclared lipid class and analyte
families, and all nine coded survey contrasts. Primary outcome is the
actual follow-up, adjusting for the first measurement. Joint significance
uses max(p_a,p_b) for the composite null of zero indirect product.
"""
import gbase as g
import gserum as a
from gbase import p,check
import numpy as np
import pyarrow.parquet as pq


def main():
    g.prepare()
    pre=g.result("grain_map")
    check(pre["forms"]["bread"]["items"]["3"][0].startswith("Whole")
          and pre["forms"]["cereal"]["items"]["3"][0].lower().startswith("oat"),"survey coding")
    v=a.inputs()
    t=v["t"]
    gap=[(t.y0-t.question),(t.gut_date-t.y0),(t.y1-t.gut_date)]
    times=[z.dt.days.quantile([.25,.5,.75]).tolist() for z in gap]
    print("CLOCK",len(t),t[g.FAM].nunique(),times,flush=True)
    schema=pq.read_schema(g.raw("lipid"))
    available={k:g.count(np.isfinite(y).all(1)) for k,y in v["molecules"].items()}
    print("PAIRS",len(schema.names),len(available),*[sum(isinstance(n,int) and n>=a for n in available.values())
                       for a in (60,80,100,120)])
    first={}
    for k in a.KEYS:
        c,x,m,h,_=a.model_input(v,k)
        first[k]=dict(n=len(x),nf=int(h.max()+1),a=a.marginal(c,x,m,h))
    a.correct([w for z in first.values() for w in z["a"].values()])
    for k,z in first.items():
        print("FIRST",k,z["n"],g.show(*[e[f] for e in z["a"].values() for f in ("beta","p","q")]))
    out=dict(first=first,times=times,availability=available,schema_columns=len(schema.names))
    for name in ("classes","molecules"):
        print("FAMILY",name,flush=True)
        out[name]=a.screen(v,v[name])
    g.write(__file__,out,["grain_map"])


if __name__=="__main__":
    main()
