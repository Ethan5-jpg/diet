import unittest
import numpy as np
import grain_crossed as a


class CrossTest(unittest.TestCase):
    def test_matching(self):
        rng=np.random.default_rng(835)
        n=140
        c=np.ones((n,1))
        x=rng.normal(size=(n,2))
        m=rng.normal(size=(n,2))
        h=np.arange(n)//2
        y=x*m[:,[0]]+rng.normal(size=(n,2))*.1
        w=a.fit(c,x,m,h,y)
        self.assertAlmostEqual(w["E"]["cross"]["beta"],2.,delta=.08)
        self.assertAlmostEqual(w["B"]["cross"]["beta"],0.,delta=.08)
        other=a.fit(c,x[:,::-1],m,h,y[:,::-1])
        self.assertAlmostEqual(other["E"]["cross"]["se"],w["E"]["cross"]["se"])
