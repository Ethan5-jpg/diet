import unittest
import serum_intervals as b
import numpy as np
import pandas as pd


class IntervalTests(unittest.TestCase):
    def test_whole_families(self):
        g=np.array([0,1,2,0,2,3,4,0])
        draw=b.resampler(g)
        rng=np.random.default_rng(774)
        for _ in range(15):
            counts=np.bincount(draw(rng),minlength=len(g))
            self.assertTrue((pd.Series(counts).groupby(g).nunique()==1).all())
            self.assertEqual(counts[[0,1,2,5,6]].sum(),5)

    def test_fixed_and_paired(self):
        rng=np.random.default_rng(131)
        n=90
        c=np.column_stack([np.ones(n),rng.normal(size=(n,2))])
        v=rng.normal(size=(n,5))
        v[:,2]=v[:,1]
        v[:,-1]+=.9*v[:,1]
        a=b.effects(c,v)
        other=b.effects(c,v[:,[0,1,3,4]])
        self.assertAlmostEqual(a["follow"],other["follow"])
        self.assertAlmostEqual(a["prior"]+a["change"],a["follow"])
        self.assertAlmostEqual(a["earlier_minus_later_b0"],0)
        self.assertAlmostEqual(a["conditioned"],a["a0"]*a["b0"])
        self.assertAlmostEqual(a["forward_lag"],a["b0"])
        self.assertAlmostEqual(a["reverse_lag"],0)

    def test_uncertainty(self):
        d=b.summary(dict(a=.3,b=-.2),np.array([[.1,-.1],[.5,-.3]]))
        self.assertAlmostEqual(d["a"]["limits"][1],.3)
        self.assertEqual(d["b"]["positive"],0)
