import unittest
import numpy as np
import grain_calendar as a


class TestCalendar(unittest.TestCase):
    def test_bias(self):
        rng=np.random.default_rng(169)
        n=164
        x=rng.normal(size=n)
        m=rng.normal(size=(n,2))
        c=np.ones((n,1))
        t=m[:,1]*x+rng.normal(size=n)
        y=t+rng.normal(size=n)*.2
        w=a.fit(c,x,m,y,np.arange(n))["B"]
        v=a.fit(np.c_[c,t],x,m,y,np.arange(n))["B"]
        self.assertGreater(w["beta"],.7)
        self.assertLess(abs(v["beta"]),.1)
        self.assertLess(v["residual"],w["residual"])
