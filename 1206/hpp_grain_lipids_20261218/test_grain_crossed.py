import unittest
import numpy as np
import grain_crossed as a


class CrossTest(unittest.TestCase):
    def test_matching(self):
        rng=np.random.default_rng(835)
        n=140
        c=np.ones((n,1))
        x=rng.normal(size=(n,2))
        m=rng.normal(size=(n,2))
        h=np.arange(n)//2
        y=x*m[:,[0]]+rng.normal(size=(n,2))*.1
        w=a.fit(c,x,m,h,y)
        self.assertAlmostEqual(w["E"]["cross"]["beta"],2.,delta=.08)
        self.assertAlmostEqual(w["B"]["cross"]["beta"],0.,delta=.08)
        other=a.fit(c,x[:,::-1],m,h,y[:,::-1])
        self.assertAlmostEqual(other["E"]["cross"]["se"],w["E"]["cross"]["se"])

    def test_analyte_units_and_longitudinal_difference(self):
        rng=np.random.default_rng(7712)
        y0=rng.normal(size=(95,2))*[3.,.1]+[5.,70.]
        y1=rng.normal(size=(95,2))*[.5,20.]+[2.,-3.]
        low,hi=a.standardize_pairs(y0,y1)
        np.testing.assert_allclose(hi.std(0,ddof=1),np.ones(2))
        diff=y1-y0
        np.testing.assert_allclose(hi-low,(diff-diff.mean(0))/y1.std(0,ddof=1),atol=1.e-12)
        scaled=a.standardize_pairs(y0*[.013,21.]+5.,y1*[.013,21.]+5.)
        np.testing.assert_allclose(scaled,(low,hi),atol=1.e-12)
        flipped=a.standardize_pairs(y0[:,::-1],y1[:,::-1])
        np.testing.assert_allclose(flipped,(low[:,::-1],hi[:,::-1]))
