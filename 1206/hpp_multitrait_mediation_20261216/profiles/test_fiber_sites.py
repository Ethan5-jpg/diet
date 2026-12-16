import unittest
import fiber_sites as s
import numpy as np


class Parallel(unittest.TestCase):
    def test_identity_and_invariance(self):
        rng=np.random.default_rng(882)
        n=850
        x=rng.normal(size=n)
        c=np.column_stack([np.ones(n),rng.normal(size=n)])
        g=np.arange(n)//2
        m=x[:,None]*[.7,.3,.2,.1]+rng.normal(size=(n,4))
        y=m@np.array([[-.4,0],[.1,.5],[0,0],[0,0]])+rng.normal(size=(n,2))
        a,b,ab,p,i,d,t=s.parallel(c,x,m,y,g)
        self.assertLess(ab[0,0],-.2)
        self.assertGreater(ab[1,1],.07)
        self.assertTrue(np.allclose(ab.sum(0),t-d))
        self.assertTrue(np.allclose(i.sum(1),0.))
        v=s.parallel(c,x,m*[2,3,-1,4],y,g)
        self.assertTrue(np.allclose(v[2],ab))
        self.assertTrue(np.allclose(v[4],i))
        with self.assertRaises(ValueError):
            s.parallel(c,x,np.column_stack([m,m[:,0]]),y,g)
