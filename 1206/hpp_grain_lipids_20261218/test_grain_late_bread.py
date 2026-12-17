import unittest
import grain_late_bread as z
import numpy as np


class LateBread(unittest.TestCase):
    def test_observed_only(self):
        rng=np.random.default_rng(913620)
        n=65
        x,m,y=rng.normal(size=n),rng.normal(size=(n,2)),rng.normal(size=(n,2))
        d=rng.normal(size=n)
        h=np.arange(n)
        c=np.c_[np.ones(n),rng.normal(size=n)]
        y[:,1]+=d*m[:,0]
        a=z.contrasts(c,h,x,m,y,d,False)
        y[:,0]=np.nan
        b=z.contrasts(c,h,x,m,y,d,False)
        self.assertEqual(a,b)
        self.assertGreater(a["diary"]["diary_E"]["beta"],.4)
