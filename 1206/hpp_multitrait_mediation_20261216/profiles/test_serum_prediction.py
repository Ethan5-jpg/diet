import unittest
import numpy as np
import serum_prediction as h


class PredictionTests(unittest.TestCase):
    def test_deletion_exactness(self):
        rng=np.random.default_rng(313)
        n=108
        g=np.r_[np.arange(90),np.arange(18)]
        c=np.column_stack([np.ones(n),rng.normal(size=(n,8)),(g==0),(g==30)])
        y=rng.normal(size=(n,3))
        blocks=[np.flatnonzero(g==k) for k in range(18)]
        count=rng.integers(0,4,size=90)
        count[[0,30]]=2
        w=count[g]
        fast=h.deleted(c,y,g,count,blocks)
        for k in np.flatnonzero(count):
            ix=np.flatnonzero(g==k)
            ref=h.direct(c,y,g,w,ix)
            np.testing.assert_allclose(fast[ix],ref,atol=1.e-8)

    def test_predictive_pattern(self):
        rng=np.random.default_rng(842)
        n=145
        g=np.arange(n)
        c=np.ones((n,1))
        x,u,l,y=rng.normal(size=(4,n))
        y+=3*u+.3*l
        v=np.column_stack([x,u,l,y])
        r=h.trial(c,v,g,[],np.ones(n))
        self.assertGreater(r["conditional.gain"],70)
        self.assertGreater(r["follow.gain"],70)
        self.assertLess(abs(r["prior.gain"]),5)
        self.assertAlmostEqual(r["follow.after"]-r["follow.before"],r["follow.gain"])
