import unittest
import grain_actual as d
import numpy as np


class Late(unittest.TestCase):
    def test_conditional(self):
        rng=np.random.default_rng(17006)
        n=160
        x=rng.normal(size=n)
        h=np.arange(n)//2
        c=np.c_[np.ones(n),rng.normal(size=n)]
        z=rng.normal(size=n)+.4*x
        m=rng.normal(size=(n,2))
        y=rng.normal(size=(n,2))
        y[:,1]+=2*m[:,0]*x
        got=d.estimates(c,h,x,m,y,"bread",z)
        self.assertGreater(got["together"]["report_E"]["beta"],.6)
        self.assertLess(abs(got["together"]["diary_E"]["beta"]),.25)
