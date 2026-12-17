"""Verify subgroup covariance and family deletion with aliased controls."""
import unittest
import dxa_timing as t
import numpy as np


class Timing(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(16)
        n=120
        self.g=np.repeat(np.arange(n//2),2)
        self.c=np.c_[np.ones(n),rng.normal(size=(n,3))]
        self.x,self.z=rng.normal(size=(2,n))
        self.y=rng.normal(size=n)+self.x*self.z+.5*self.z

    def test_deletion(self):
        g,x,z,y=self.g,self.x,self.z,self.y
        c=np.c_[self.c,g==0,self.c[:,2]]
        out=t.deletions(c,x,z,y,g)
        v=[]
        for i in range(60):
            a=g!=i
            w=np.c_[c,x,z,x*z][a]
            v.append(np.linalg.lstsq(w,y[a],rcond=None)[0][-1])
        np.testing.assert_allclose([out["min"],out["max"]],[min(v),max(v)])

    def test_split(self):
        g,x,z,y=self.g,self.x,self.z,self.y
        mask=np.arange(len(g))%2==0
        c=self.c
        d=t.split_test(c,x,z,y,g,mask)
        # Each family contributes one person to each group.
        w=np.c_[c,x,z,x*z]
        u=[]
        for sel in (mask,~mask):
            e=y[sel]-w[sel]@np.linalg.lstsq(w[sel],y[sel],rcond=None)[0]
            u.append(e*np.linalg.pinv(w[sel])[-1])
        expected=np.linalg.norm(u[0]-u[1])*np.sqrt(60/(60-w.shape[1]))
        self.assertAlmostEqual(d["contrast"]["se"],expected)


if __name__=="__main__":
    unittest.main()
