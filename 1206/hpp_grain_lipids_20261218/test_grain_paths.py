import unittest
import gserum as a
import gmed as d
import numpy as np


class Mediation(unittest.TestCase):
    def test_paths(self):
        rng=np.random.default_rng(11602)
        n=230
        c=np.c_[np.ones(n),rng.normal(size=(n,4))]
        h=np.arange(n)//2
        for binary in [False,True]:
            x=rng.normal(size=n)
            if binary:
                x=(x>0).astype(float)
            m=np.c_[x,-.3*x]+rng.normal(size=(n,2))
            l=x*.2+m[:,0]*.2+rng.normal(size=n)
            y=np.c_[l,l+.6*m[:,0]+.4*x*m[:,1]+rng.normal(size=n)]
            z=d.paths(c,x,m,y,binary)
            old=a.estimate(c,a.exposure(x,binary),a.p.io.dosage(m),h,a.p.scaled(y))
            for k in ("E","B"):
                e=old["taxa"][k]
                self.assertAlmostEqual(z[k+".ab"],e["indirect"]["beta"])
                self.assertAlmostEqual(z[k+".conditional"],e["given"])
                self.assertAlmostEqual(z[k+".index"],z[k+".at_high"]-z[k+".at_low"])
                self.assertAlmostEqual(z[k+".index"],e["index"]["beta"])
            self.assertAlmostEqual(z["total"],z["initial_only"]+z["sum.ab"]+z["direct"])
            self.assertEqual(d.bootstrap(c,x,m,y,h,5,50)["valid"],50)
