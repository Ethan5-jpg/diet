import unittest
import numpy as np
import grain_diary_check as d


class TestActualPairs(unittest.TestCase):
    def test_match(self):
        rng=np.random.default_rng(41)
        n=121
        x=rng.normal(size=n)
        m=rng.normal(size=(n,2))
        y=np.c_[rng.normal(size=n),m[:,1]*x+rng.normal(size=n)*.1]
        y[:11,0]=np.nan
        m[-2:]=np.nan
        c=np.ones((n,1))
        w=d.model(c,np.arange(n),m,x,2*x,y,True)
        self.assertEqual(w["n"],108)
        self.assertAlmostEqual(w["predicted"]["B"]["beta"],w["observed"]["B"]["beta"])
        self.assertEqual(d.model(c,np.arange(n),m,x,2*x,y,False)["n"],119)
        self.assertIsNone(d.model(c,np.arange(n),m,x,np.zeros(n),y,False))
