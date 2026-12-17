import unittest
import numpy as np
import grain_time_comparison as m


class TimingTest(unittest.TestCase):
    def test_order_reversal(self):
        rng=np.random.default_rng(81490)
        x=rng.normal(size=172)
        a=rng.normal(size=(172,2))
        b=rng.normal(size=(172,2))
        y=a[:,0]*x+rng.normal(size=len(x))*.2
        c=np.ones((len(x),1))
        h=np.arange(len(x))//2
        w=m.fit(c,x,a,b,h,y)["E"]
        v=m.fit(c,x,b,a,h,y)["E"]
        for tag in ("diff","joint_diff"):
            self.assertGreater(w[tag]["ci"][0],0)
            self.assertAlmostEqual(w[tag]["beta"],-v[tag]["beta"])
            self.assertAlmostEqual(w[tag]["se"],v[tag]["se"])
