import unittest
import pe_refit as pe
import numpy as np


class History(unittest.TestCase):
    def test_known_and_swapped(self):
        r=np.random.default_rng(928)
        n=180
        x=r.normal(size=n)
        c=np.column_stack((np.ones(n),r.normal(size=n)))
        d=(r.random(n)<.5).astype(float)
        z=x*(.2+.5*d)+r.normal(size=n)
        y=x*z*(.01-.67*d)+x*(.7+.2*d)+.2*z+.4*d+.5*c[:,1]
        row=pe.slopes(c,x,z,d,y)
        self.assertAlmostEqual(row["gap"],-.67)
        self.assertAlmostEqual(row["changed_product"],-.66)
        self.assertAlmostEqual(row["changed_mediated"],-.66*row["changed_a"])
        rev=pe.slopes(c,x,z,1-d,y)
        self.assertAlmostEqual(rev["mediated_gap"],-row["mediated_gap"])
        for k in ("product","mid","q25","q75"):
            self.assertAlmostEqual(rev["changed_"+k],row["stable_"+k])

    def test_prior_interaction_and_scale(self):
        r=np.random.default_rng(9821)
        y0,x,z=r.normal(size=(3,115))
        d=np.r_[np.zeros(55),np.ones(60)]
        c=np.ones((len(d),1))
        y1=.5*y0-.3*y0*d+2.*x*z*d+2.*x+.6*z
        b=pe.batch(c,x,z,d,np.c_[y0,y1])
        self.assertAlmostEqual(b["conditioned.gap"],2./y1.std(ddof=1))
        self.assertAlmostEqual(b["follow.gap"]-b["prior.gap"],b["change.gap"])


if __name__=="__main__":
    unittest.main()
