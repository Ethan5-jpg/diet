import unittest
import gbridge as d
import numpy as np
import pandas as pd


class Common(unittest.TestCase):
    def test_shared_units(self):
        rng=np.random.default_rng(730811)
        y=rng.normal(size=(93,2))
        y[:,0]=(y[:,1]>0).astype(float)
        a,b=d.common(y,y.copy(),np.array([False,True]))
        self.assertTrue(np.array_equal(a,b))
        self.assertAlmostEqual(np.ptp(a[:,0]),1.)
        self.assertAlmostEqual(a[:,1].std(ddof=1),1.)

    def test_transfer(self):
        rng=np.random.default_rng(856710)
        n=160
        x=rng.normal(size=n)
        m=np.c_[x+.4*rng.normal(size=n),rng.normal(size=n)]
        v=dict(x=pd.DataFrame({"bread":x}),family=np.arange(n)//2,
               c=np.c_[np.ones(n),rng.normal(size=n)],logs=m)
        y=rng.normal(size=(n,2))
        y[:,1]+=m[:,0]
        ans=d.eq(v,v,y,["bread"])
        row=d.contrast(ans,[1.],123)["indirect"]["E"]
        self.assertAlmostEqual(row["paired"],row["value"])
        self.assertAlmostEqual(row["heterogeneity"]["beta"],0.)
        self.assertAlmostEqual(row["value"],row["external"]["beta"]*row["b"]["beta"])
