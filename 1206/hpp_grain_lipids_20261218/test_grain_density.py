import unittest
import numpy as np
import grain_density as d


class TestDensity(unittest.TestCase):
    def test_isocaloric(self):
        rng=np.random.default_rng(88)
        n=440
        v=rng.uniform(size=(n,3))
        x=rng.uniform(size=(n,len(d.l.NAMES)+4))
        e=v[:,1]*rng.uniform(size=n)
        v[:,0]=.8*v[:,1]+2*e
        x[:,d.l.NAMES.index("flat")+1]+=v[:,0]
        y=v[:,1]-.25*e+rng.normal(size=n)*.01
        z=d.evaluate(np.ones((n,1)),np.arange(n),x,v,{"1.5":e},np.c_[y,-y],np.ones(n,bool))
        self.assertAlmostEqual(z["high1.5"]["E"]["beta"],-.25,delta=.02)
        self.assertAlmostEqual(z["total"]["E"]["beta"],-.125,delta=.01)
