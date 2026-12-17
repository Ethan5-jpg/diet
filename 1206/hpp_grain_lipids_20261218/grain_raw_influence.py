"""Family deletion and maximum tests for every assay eligible on its native scale."""
import gbase as g
import gassay as u
import gserum as a
import grain_influence as first
from gbase import check


def main():
    g.prepare()
    old=g.result("grain_assay")["strict"]
    v=a.inputs()
    vals,cover=u.stored(v,u.fields())
    check(cover==old["coverage"],"direct amounts")
    v["molecules"]=vals
    ans=first.assess(v,"molecules",old["screen"],first.DRAWS)
    g.write(__file__,dict(results=ans,draws=first.DRAWS,seed=first.SEED),["grain_assay"])


if __name__=="__main__":
    main()
