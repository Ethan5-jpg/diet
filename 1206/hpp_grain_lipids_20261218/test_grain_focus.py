import unittest
import gfocal as f
import numpy as np


class Sensitivity(unittest.TestCase):
    def test_decomposition(self):
        rng=np.random.default_rng(61108)
        n=100
        x,l=rng.normal(size=(2,n))
        c=np.c_[np.ones(n),rng.normal(size=n)]
        m=rng.normal(size=(n,2))
        y=l*.4+x*m[:,0]+rng.normal(size=n)
        h=np.arange(n)//2
        a,b,d=[f.fit(c,x,m,h,u) for u in (l,y,y-l)]
        self.assertAlmostEqual(d["E"]["beta"],b["E"]["beta"]-a["E"]["beta"])
        self.assertAlmostEqual(b["difference"]["beta"],b["E"]["beta"]-b["B"]["beta"])
        self.assertLess(b["E"]["q25"]["beta"],b["E"]["q75"]["beta"])
