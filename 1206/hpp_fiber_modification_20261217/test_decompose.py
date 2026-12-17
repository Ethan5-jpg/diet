import unittest
import refit_joint as r
import decompose as de
import study_io as io
import numpy as np


class TestDecomposition(unittest.TestCase):
    def test_partition(self):
        p = de.partition(.25,.2,.32,.4)
        self.assertAlmostEqual(p["pure"],.03)
        self.assertAlmostEqual(p["high"],.13)
        self.assertAlmostEqual(p["mediated_int"],.1)
        self.assertAlmostEqual(p["total"],.28)
        for ref in (-1.,1.):
            w = de.partition(.25,.2,.32,.4,ref=ref)
            self.assertAlmostEqual(p["total"],w["total"])
            self.assertAlmostEqual(p["cde"]+p["reference"],w["cde"]+w["reference"])

    def test_gap(self):
        # All sign combinations. The independent disturbances make the mediator model full rank.
        from itertools import product
        x,h,e,p = np.array(list(product([-1.,1.],repeat=4))).T
        m=.5*x+.4*x*h+e
        y=x+.3*m+.31*m*h+.7*x*m
        v=np.c_[x,m,h,p]
        c=np.ones((len(x),1))
        row=de.calc(c,v,y[:,None])[0]
        self.assertAlmostEqual(row["shannon_low"],(.5-.4)*(.3-.31))
        self.assertAlmostEqual(row["shannon_high"],(.5+.4)*(.3+.31))

    def test_clock(self):
        rng=np.random.default_rng(2397)
        v=io.dosage(rng.normal(size=(177,4)))
        y=np.c_[v[:,2],v[:,3]]+rng.normal(size=(177,2))
        c=np.c_[np.ones(len(y)),rng.normal(size=len(y))]
        rows=r.evaluate(c,v,y,y[:,:1])
        for name in r.FOCUS:
            self.assertAlmostEqual(rows["follow."+name]-rows["prior."+name],rows["change."+name])

    def test_simultaneous(self):
        d=de.summary({"a":.1,"b":.3},[dict(a=a,b=b) for a,b in [(1,2),(2,2),(2,3),(3,4)]],["a"])
        self.assertIn("sim",d["rows"]["a"])
        self.assertNotIn("sim",d["rows"]["b"])


if __name__=="__main__":
    unittest.main()
