import unittest
import gabsence as a
import numpy as np


class Missingness(unittest.TestCase):
    def test_no_missing(self):
        rng=np.random.default_rng(8367)
        x=rng.normal(size=136)
        c=np.c_[np.ones(136),rng.normal(size=136)]
        h=np.arange(136)//2
        m=np.c_[.25*x,-.15*x]+rng.normal(size=(136,2))
        y=rng.normal(size=(136,2))
        y[:,1]+=m[:,0]
        z=a.fractions(c,x,m,y,False)
        np.testing.assert_allclose(z[2],0.)
        np.testing.assert_allclose(z[6],z[7])
        np.testing.assert_allclose(z[8],z[9])
        y[:40,0]=np.nan
        y[-10:,1]=np.nan
        got=a.sample(c,x,m,y,h,55,93)
        self.assertEqual(got["valid"],55)
        w=a.weighted(c,x,m,y,h,np.ones((len(h),2)))
        self.assertLessEqual(w["ess"],86.)
        self.assertLessEqual(w["max"],10.)
