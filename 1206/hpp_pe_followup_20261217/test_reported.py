import unittest
import pe_reported as r
import pe_calibration as cal
import numpy as np
import pandas as pd


class History(unittest.TestCase):
    def test_reported(self):
        rng=np.random.default_rng(3301)
        a=pd.DataFrame({"veg":rng.normal(size=64)})
        b=a+rng.normal(size=(64,1))
        g=np.arange(64)
        ok=np.ones(64,bool)
        self.assertFalse(r.summary([a,b],g,ok,g<9,["veg"]))
        t=r.summary([a,b],g,ok,g<10,["veg"])["veg"]
        self.assertEqual(t["n"],[54,10])
        self.assertAlmostEqual(t["yes"]["change"]["beta"],(b-a).veg[:10].mean())

    def test_interaction(self):
        rng=np.random.default_rng(77222)
        n=300
        x,m=rng.normal(size=(2,n))
        d=rng.integers(0,2,n).astype(float)
        g=np.arange(n)
        c=np.ones((n,1))
        y=x-.7*d*x+m*.01
        h=cal.fit(c,x,y,d,g)
        self.assertAlmostEqual(h["slopes"][0],1.,delta=.01)
        self.assertAlmostEqual(h["slopes"][1],.3,delta=.01)
        self.assertAlmostEqual(h["interaction"]["beta"],-.7,delta=.01)
