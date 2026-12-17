import unittest
import pe_core as p
import pe_stats as st
import pe_shares as s
import pe_tracking as tr
import numpy as np


class Contributions(unittest.TestCase):
    def test_symmetry(self):
        f={k:float(int(k).bit_count()**2) for k in range(8)}
        self.assertTrue(np.allclose(s.allocate(f),[3.,3.,3.]))
        v=np.arange(8)
        self.assertTrue(np.allclose(s.allocate(v),[1.,2.,4.]))

    def test_additivity(self):
        rng=np.random.default_rng(32)
        n=109
        c=np.c_[np.ones(n),rng.normal(size=(n,3))]
        d=rng.integers(0,2,n)
        x=rng.normal(size=n)
        u=rng.lognormal(size=(n,3))*.0002
        u[0]=0.
        y=rng.normal(size=n)
        z,v=s.split_marker(u)
        a=s.numerator(c,d,x,y,z,v)
        ans=st.single(c,x,d,z,y,np.arange(n))[0]["gap"]["beta"]
        self.assertAlmostEqual(a.sum(),ans)
        h=s.variance(c,d,x,y,u)
        self.assertTrue((h>=0.).all() and h.sum()<1.)
        self.assertTrue(np.allclose(h[::-1],s.variance(c,d,x,y,u[:,::-1])))

    def test_reference(self):
        a=np.array([[0.,.3,.7],[.1,.4,.5]])
        out=tr.species(a,0,[1,2])
        self.assertEqual(out["presence"].tolist(),[0.,1.])
        self.assertTrue(np.isfinite(out["ref"]).all())
