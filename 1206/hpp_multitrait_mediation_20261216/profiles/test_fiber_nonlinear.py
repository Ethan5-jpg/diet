import unittest
import fiber_nonlinear as f
import numpy as np


class SeparateSlopes(unittest.TestCase):
    def test_fwl_and_cluster(self):
        n=820
        rng=np.random.default_rng(15)
        x,z=rng.normal(size=(2,n))
        m=.4*x+z+rng.normal(size=n)
        y=np.column_stack([m+.3*z,-.5*m])+rng.normal(size=(n,2))
        g=np.arange(n)//2
        first=np.column_stack([x,m])
        second=np.column_stack([m,y])
        q=f.orthogonal(np.column_stack([np.ones(n),z]))
        w=f.orthogonal(np.column_stack([q,x]))
        a,b,ab,p,se=f.score(first-q@(q.T@first),second-w@(w.T@second),g)
        self.assertTrue(np.allclose(ab,f.many(q,x,m,y,g)["ab"]))
        self.assertTrue((p<.05).all())
        self.assertTrue((se>0).all())

    def test_nonlinear_fit(self):
        n=270
        rng=np.random.default_rng(81)
        z=rng.normal(size=(n,3))
        x=rng.normal(size=n)
        m=.6*x+z[:,0]**2+rng.normal(size=n)
        y=(-m+z[:,1]+rng.normal(size=n))[:,None]
        rows=f.estimate(z,x,m,y,np.arange(n)//2,["y"],seeds=[101])
        self.assertEqual(set(rows["models"]),set(f.METHODS))
        for d in rows["models"].values():
            self.assertLess(d["y"]["ab"],-.15)
