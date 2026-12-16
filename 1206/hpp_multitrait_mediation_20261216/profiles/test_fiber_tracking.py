import unittest
import fiber_tracking as t
import numpy as np


class Tracking(unittest.TestCase):
    def test_noisy_half_change(self):
        rng=np.random.default_rng(248)
        n=30000
        x,w,a,b=rng.normal(size=(4,n))
        blocks=np.column_stack([x+a,x+b])
        obs,correct,ratio=t.correction(np.ones((n,1)),blocks,x+w)
        self.assertAlmostEqual(ratio,2/3,delta=.02)
        self.assertAlmostEqual(correct,1/np.sqrt(2),delta=.02)
        self.assertGreater(correct,obs)

    def test_failed_sensitivity(self):
        x=np.arange(10.)
        a,b,r=t.correction(np.ones((10,1)),np.column_stack([x,-.6*x]),x)
        self.assertTrue(np.isnan(b))
        self.assertLess(r,0)
        out=t.summary({"a":1.,"b":.2},{"a":.02},np.array([[1,.1],[.9,np.nan],[.8,-.9]]))
        self.assertIsNone(out["b"]["limits"])
        self.assertEqual(out["b"]["valid"],2)

    def test_remove_stable_difference(self):
        rng=np.random.default_rng(94)
        n=2000
        c=np.column_stack([np.ones(n),rng.normal(size=n)])
        shared,dx,xnoise,mnoise=rng.normal(size=(4,n))
        m0=shared+mnoise
        x0=shared+xnoise
        x1=x0+dx
        m1=m0+.4*dx+rng.normal(size=n)
        beta,p=t.link(c,x1-x0,m1-m0,np.arange(n)//2)
        self.assertAlmostEqual(beta,.4/np.sqrt(1.16),delta=.06)
        self.assertLess(p,.001)
