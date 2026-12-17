import unittest
import numpy as np
import pe_portions as f


class Contrasts(unittest.TestCase):
    def test_rectangle_and_support(self):
        rng=np.random.default_rng(398314)
        n=200
        x,z=rng.uniform(-1,1,(2,n))
        d=np.arange(n)%2
        g=np.arange(n)//2
        c=np.c_[np.ones(n),rng.normal(size=n)]
        y=.3*x+.1*z+.2*x*z-.5*x*z*d+rng.normal(size=n)*.005
        u=[-.5,.5]
        v=[-.25,.5]
        hull=f.support(x,z,d,u,v)
        self.assertTrue(all(all(a["inside"]) for a in hull))
        for curved in (True,False):
            results=f.estimates(c,x,z,d,y,g,u,v,curved)
            self.assertAlmostEqual(results["no_low"]["beta"],.25,delta=.01)
            self.assertAlmostEqual(results["yes_high"]["beta"],.15,delta=.01)
            self.assertAlmostEqual(results["gap"]["beta"],-.375,delta=.01)

    def test_marginal_range_not_joint(self):
        x=np.tile(np.repeat(np.array([0.,0.,1.]),10),2)
        y=np.tile(np.repeat(np.array([0.,1.,0.]),10),2)
        g=np.repeat([0,1],30)
        for a in f.support(x,y,g,[0.,.8],[0.,.8]):
            self.assertEqual(a["inside"],[True,True,True,False])
