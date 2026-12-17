"""Family bootstrap of exploratory paths chosen after the full screen.

The intervals refit both parallel mediators jointly, including all within-
sample scales, without correcting for candidate selection. Always include
the full-screen adjusted p and both the total and taxon-specific results.
"""
import gbase as g
import gmed as med
import gserum as a
from gbase import check
import numpy as np

DRAWS=4999
SEED=620041


def main():
    g.prepare()
    old=g.result("grain_serum")
    v=a.inputs()
    out={}
    for i,(tag,(k,lipid)) in enumerate(med.TARGETS.items()):
        source,ok,args=med.arrays(v,k,lipid)
        z=med.bootstrap(*args,SEED+i,DRAWS)
        prev=old[source]["rows"][k+"|"+lipid]["taxa"]
        t=z["results"]
        for name in g.SPECIES:
            e=prev[name]
            for label,test in (("ab","indirect"),("index","index"),("interaction","modify")):
                r=t[name+"."+label]
                check(np.isclose(r["beta"],e[test]["beta"]),"screen and path")
                r.update(screen={m:e[test][m] for m in ("p","q","holm")})
        z.update(exposure=k,lipid=lipid)
        out[tag]=z
        print("PATH",tag,z["n"],z["valid"],*[med.contrast(t[j+".ab"]) for j in (*g.SPECIES,"sum")],flush=True)
        print("MOD",tag,*[med.contrast(t[j+".index"]) for j in g.SPECIES])
        if tag in ("pcether","behenic","oat","whole"):
            j="B" if tag=="oat" else "E"
            for keys in (("a","b","conditional"),("earlier","follow","delta"),("interaction","at_low","at_high")):
                print("CASE",tag,j,keys[0],*[med.contrast(t[j+"."+key]) for key in keys])
    g.write(__file__,dict(seed=SEED,targets=out),["grain_serum"])


if __name__=="__main__":
    main()
