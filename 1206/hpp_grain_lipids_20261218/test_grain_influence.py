import unittest
import gresample as r
import numpy as np


class Resample(unittest.TestCase):
    def test_delete(self):
        rng=np.random.default_rng(1976)
        n=80
        h=np.r_[np.arange(75),np.arange(5)]
        x=rng.normal(size=(n,2))
        y=rng.normal(size=n)
        c=np.c_[np.ones(n),rng.normal(size=n),h==2,h==21]
        a=np.c_[c,x]
        b,u,loo=r.delete(c,x,y,h)
        np.testing.assert_allclose(b,np.linalg.lstsq(a,y,rcond=None)[0][-2:])
        expected=[np.linalg.lstsq(a[h!=j],y[h!=j],rcond=None)[0][-2:] for j in np.unique(h)]
        np.testing.assert_allclose(loo,expected,atol=1.e-10)
        np.testing.assert_allclose(u.sum(0),0.,atol=1.e-10)

    def test_signs(self):
        rng=np.random.default_rng(1976)
        n=79
        x=rng.normal(size=(n,2))
        y=rng.normal(size=n)+x[:,0]
        h=np.arange(n)//2
        c=np.c_[np.ones(n),rng.normal(size=n)]
        sm,both=r.single_and_joint(c,x,y,h)
        for u,j in [(sm,1),(both,2)]:
            self.assertTrue(np.allclose((u*u).sum(0),1.))
            a,b=r.signs(u,8,999,j)
            self.assertGreaterEqual(b.min(),.001)
            self.assertTrue((a<=b).all())
            if j==2:
                self.assertEqual(a[0],b[0])
            self.assertLess(a[0],.05)
