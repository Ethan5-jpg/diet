import unittest
import pe_grains as h
import numpy as np


class GrainSwap(unittest.TestCase):
    def test_equal_unit(self):
        rng=np.random.default_rng(761)
        n=244
        c=np.c_[np.ones(n),rng.normal(size=n)]
        x=rng.gamma(1,1,(n,7))
        np.testing.assert_allclose(h.broad(x).sum(1),x.sum(1))
        np.testing.assert_allclose(h.three(x).sum(1),x.sum(1))
        prev=rng.gamma(1,1,(n,7))
        g=np.arange(n)//2
        a,b=[rng.normal(size=(n,8)) for _ in range(2)]
        b[:,2]+=2*h.broad(x)[:,1]-x[:,0]
        row,parts=h.run(c,g,x,b,prev,a)
        z=h.broad(x)
        q=np.c_[c,h.broad(prev),h.p.io.dosage(a[:,2]),z[:,2:],z[:,0]+z[:,1]]
        check=h.st.test(q,z[:,1],h.p.io.dosage(b[:,2]),g)[0]
        self.assertAlmostEqual(row["rectale"]["beta"],check["beta"])
        self.assertAlmostEqual(row["rectale"]["se"],check["se"])
        self.assertEqual(len(parts),12)
        d=rng.integers(0,2,n).astype(float)
        self.assertEqual(len(h.history(c,g,x,b,prev,a,d)),2)

    def test_ratio(self):
        rng=np.random.default_rng(762)
        a=rng.dirichlet(np.ones(13),100)
        m=h.markers(a,[2,6,7])
        self.assertEqual(m.shape,(100,8))
        np.testing.assert_allclose(m[:,4],m[:,6]-m[:,5])
