import unittest
import numpy as np
import grain_prior as r


class TestTiming(unittest.TestCase):
    def test_terms(self):
        n=401
        rng=np.random.default_rng(335)
        m=rng.normal(size=(n,2))
        x=(rng.normal(size=n)>0).astype(float)
        y=m[:,1]*x+.1*rng.normal(size=n)
        y[:12]=np.nan
        c=np.c_[np.ones(n),rng.normal(size=n)]
        a=r.analyze(c,np.arange(n),x,m,y,True)
        self.assertEqual(a["n"],n-12)
        self.assertLess(a["interaction"]["B"]["p"],1.e-6)
        self.assertIsNone(r.analyze(c,np.arange(n),np.zeros(n),m,y,True))
