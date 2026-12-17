import unittest
import numpy as np
import grain_history as t


class TestHistory(unittest.TestCase):
    def test_modification(self):
        n=300
        rng=np.random.default_rng(11)
        x=rng.normal(size=n)
        m=rng.normal(size=(n,2))
        y=rng.normal(size=(n,2))
        d=(rng.normal(size=n)>0).astype(float)
        y[:,1]=.1*y[:,1]+(1.+d)*y[:,0]+m[:,0]*x*(.8-1.2*d)
        fit=t.estimate(np.ones((n,1)),np.arange(n),x,m,d,y)
        self.assertAlmostEqual(fit["E"]["gap"]["beta"],-1.2,delta=.05)
        self.assertAlmostEqual(fit["B"]["gap"]["beta"],0.,delta=.05)
        self.assertAlmostEqual(fit["E"]["yes"]["beta"],-.4,delta=.05)
