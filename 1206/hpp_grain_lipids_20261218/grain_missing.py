"""Higher precision indirect paths and an explicit missingness check.

Selected estimates, not independent replication. Use cluster resampling with
within-draw scales. Report all-reporter and inverse availability weighting as
sensitivity analyses, not corrections guaranteed to remove selection bias.
"""
import gbase as g
import gserum as a
import gmed as med
import gabsence as u
import numpy as np
from gbase import p,check

CASES=("behenic","oat","whole")
SEED=711081
DRAWS=19999


def main():
    g.prepare()
    old=g.result("grain_paths")["targets"]
    v=a.inputs()
    out={}
    for j,tag in enumerate(CASES):
        k,lipid=med.TARGETS[tag]
        h="B" if tag=="oat" else "E"
        _,ok,args=med.arrays(v,k,lipid)
        goal=med.bootstrap(*args,SEED+j,DRAWS)
        check(np.isclose(goal["results"][h+".ab"]["beta"],
              old[tag]["results"][h+".ab"]["beta"]),"same original sample")
        print("RECHECK",tag,goal["valid"],*[med.contrast(goal["results"][h+"."+t])
              for t in ("ab","conditional","delta")],flush=True)
        x=v["x"][k].to_numpy(float)
        mask=np.isfinite(x)
        y=v["molecules"][lipid][mask]
        allargs=(v["c"][mask],x[mask],v["logs"][mask],y,p.groups(v["family"][mask]))
        z=u.sample(*allargs,DRAWS,SEED+j+200)
        remain=[k for k in v["recipe"][0] if k!="lipid:"+lipid]
        coverage=np.column_stack([w.loc[v["t"].index,remain].notna().mean(1).to_numpy() for w in v["waves"]])
        weight=u.weighted(*allargs,coverage[mask])
        for group in ("all_a","paired_a","gap_a","expanded","later","all_later","change"):
            print("MISSING",tag,h,group,med.contrast(z["summary"][group][h]))
        print("WEIGHT",tag,g.show(weight["ess"],weight["max"],*weight["ab"],*weight["expanded"]),flush=True)
        out[tag]=dict(complete=goal,all=z,weighted=weight,n=int(mask.sum()),observed=int(np.isfinite(y[:,1]).sum()))
    g.write(__file__,dict(seed=SEED,results=out),["grain_paths"])


if __name__=="__main__":
    main()
