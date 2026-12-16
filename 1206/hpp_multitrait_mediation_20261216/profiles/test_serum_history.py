import unittest
import serum_history as h
import numpy as np


class HistoryTests(unittest.TestCase):
    def test_difference(self):
        rng=np.random.default_rng(977)
        n=240
        g=np.arange(n)//2
        d=np.arange(n)%2
        x=rng.normal(size=n)
        u=x*(d+.3)+rng.normal(size=n)
        y=u*(d+1)+rng.normal(size=n)
        c=np.column_stack([np.ones(n),d])
        a=h.equations(c,x,u,y,d,g)
        for j in (0,1):
            w=d==j
            m=np.column_stack([np.ones(w.sum()),x[w],u[w]])
            ma=np.linalg.lstsq(m[:,:2],u[w],rcond=None)[0][1]
            mb=np.linalg.lstsq(m,y[w],rcond=None)[0][2]
            self.assertAlmostEqual(a["ab"]["values"][j],ma*mb)
        self.assertLess(a["ab"]["p"],.001)
        self.assertAlmostEqual(a["ab"]["gap"],h.equations(c,x,u,y,d))
        self.assertAlmostEqual(a["ab"]["gap"],-h.equations(c,x,u,y,1-d))

    def test_reuse_scales(self):
        rng=np.random.default_rng(804)
        n=160
        v=rng.normal(size=(n,4))
        d=rng.integers(2,size=n)
        c=np.column_stack([np.ones(n),rng.normal(size=n)])
        z=h.evaluate(c,v,d)
        self.assertAlmostEqual(z["change"],z["follow"]-z["prior"])
        self.assertAlmostEqual(z["follow"],h.evaluate(c,v,d,np.arange(n))["follow"]["ab"]["gap"])
