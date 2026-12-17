import unittest
import pe_common_sources as h
import numpy as np


class Evidence(unittest.TestCase):
    def test_same_sign(self):
        p=np.array([.01,.001,.03])
        b=np.array([.3,.2,.4])
        self.assertAlmostEqual(h.support(b,p,2),.02)
        self.assertAlmostEqual(h.support(b,p,3),.03)
        self.assertAlmostEqual(h.support(-b,p,3),.03)
        b[1]*=-1.
        self.assertAlmostEqual(h.support(b,p,2),.06)
        self.assertEqual(h.support(b,p,3),1.)

    def test_combination(self):
        rng=np.random.default_rng(93781)
        def study(n):
            x=rng.normal(size=(n,5))
            m=rng.normal(size=(n,4))
            m[:,2]+=x[:,1]-x[:,0]
            return h.contrasts(np.ones((n,1)),np.arange(n)//2,x,m)
        out=h.combine([study(n) for n in (650,900,70)])
        self.assertEqual(len(out),40)
        a=out["grain.veg.rectale"]
        self.assertAlmostEqual(a["pool"]["beta"],2.,delta=.15)
        self.assertLess(a["third"]["holm"],.05)
