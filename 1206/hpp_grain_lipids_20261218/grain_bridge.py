"""Do the reported first paths persist at fixed weekly amount?

Use identical units for the external and internal first stages. Compare
single questions to all co-selected types in one model. Preserve all 14
post-screen models per organism and test direct type contrasts.
"""
import gbase as g
import gbridge as d
import gserum as a
import gassay as u
from gbase import p,check
import numpy as np


def main():
    g.prepare()
    prior=g.result("grain_validate")
    g.result("grain_paths")
    g.result("grain_flakes")
    v=a.inputs()
    v["molecules"].update(u.readings(v["t"],["pc_40:8","coenzyme_q10"]))
    donor=d.donor(v)
    check(len(donor["x"])==prior["n"],"same external sample")
    rows={}
    for i,(tag,(key,lipid)) in enumerate(d.CASES.items()):
        y=v["classes"].get(lipid,v["molecules"].get(lipid))
        for kind,names in [("single",[key]),("together",d.design(key))]:
            out=d.eq(v,donor,y,names)
            eye=np.eye(len(names))
            axes={key:eye[names.index(key)]}
            if kind=="together":
                if key=="whole":
                    axes["whole-white"]=eye[names.index("whole")]-eye[names.index("white")]
                if key=="flakes":
                    axes["flakes-oatmeal"]=eye[names.index("flakes")]-eye[names.index("oatmeal")]
            for j,(label,w) in enumerate(axes.items()):
                rows[tag+"."+kind+"."+label]=d.contrast(out,w,630132+i*10+j*2)
    for field in ("indirect","index"):
        tests=[t[field][k] for t in rows.values() for k in g.SPECIES]
        print("FAMILY",field,a.correct(tests))
    for tag,row in rows.items():
        for k in g.SPECIES:
            q=row["indirect"][k]
            w=row["index"][k]
            print("TRANSFER",tag,k,row["n"],row["donors"],g.show(q["a"]["beta"],q["external"]["beta"],
                  q["external"]["p"],q["heterogeneity"]["p"],q["b"]["beta"],q["b"]["p"],q["value"],
                  *q["ci"],q["holm"],w["b"]["beta"],w["b"]["p"],w["value"],w["holm"]))
    g.write(__file__,rows,["grain_validate","grain_paths","grain_flakes"])


if __name__=="__main__":
    main()
