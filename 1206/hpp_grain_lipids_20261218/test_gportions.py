import unittest
import numpy as np
import gportions as d


class TestPortions(unittest.TestCase):
    def test_equal_energy(self):
        rng=np.random.default_rng(12)
        n=200
        c=np.ones((n,1))
        h=np.arange(n)
        k=rng.uniform(size=n)
        z=k+rng.uniform(size=n)
        y=2*k+.5*z+.04*rng.normal(size=n)
        x=np.c_[rng.uniform(size=(n,len(d.l.NAMES)+4))]
        x[:,1+d.l.NAMES.index("pasta")]=z
        data={"pasta":np.c_[z,k,k>.5]}
        v=d.panel(c,h,x,data,np.c_[y,-y])["pasta"]["results"]
        self.assertAlmostEqual(v["fixed_energy"]["E"]["beta"],.5,delta=.05)
        self.assertGreater(v["fiber"]["E"]["beta"],1.)
        self.assertIsNone(d.slope(np.c_[c,z],h,z,np.c_[y,-y]))
