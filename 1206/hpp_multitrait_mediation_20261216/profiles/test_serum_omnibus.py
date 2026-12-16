import unittest
import serum_omnibus as h
import numpy as np


class OmnibusTests(unittest.TestCase):
    def test_clusters_and_signs(self):
        g=np.repeat(np.arange(3),2)
        y=np.arange(6,dtype=float)
        u=y-y.mean()
        w=h.score(np.ones((6,1)),u,y,g,3)
        v=np.bincount(g,weights=u*u)
        np.testing.assert_allclose(w,v/np.linalg.norm(v))
        signs=np.array([[1,1,1],[1,-1,1],[1,1,-1]],dtype=float)
        z=h.tests(np.column_stack([w,w]),signs,.8,["a","b"])
        self.assertAlmostEqual(z["sum"],z["maximum"]*2)
        self.assertEqual(z["p_sum"],z["p_max"])
        self.assertEqual(z["joint_sum"],.8)

    def test_common_pairs(self):
        n=132
        g=np.arange(n)//2
        rng=np.random.default_rng(42)
        v=rng.normal(size=(n,2))
        v[0,0]=np.nan
        v[1,1]=np.nan
        d=rng.normal(size=(n,3))
        a,b,z=h.columns(np.ones((n,1)),d[:,0],d[:,1],dict(valid=v,flat=np.ones_like(v)),g)
        self.assertEqual(b,["valid"])
        self.assertEqual(z,[130])
        for w in a.values():
            self.assertEqual(w.shape,(66,1))
            self.assertAlmostEqual(w[0,0],0.)
            self.assertAlmostEqual(np.linalg.norm(w),1.)
