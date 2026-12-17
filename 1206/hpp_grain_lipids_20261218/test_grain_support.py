import unittest
import grobust as u
from itertools import combinations
import numpy as np


class Robust(unittest.TestCase):
    def test_pair_deletion(self):
        rng=np.random.default_rng(1502)
        n=60
        h=np.arange(n)//3
        c=np.c_[np.ones(n),rng.normal(size=n),h==5]
        x,y=rng.normal(size=(2,n))
        m=rng.normal(size=(n,2))
        y+=2*x*m[:,0]
        a=np.c_[c,x,m,x[:,None]*m]
        z=u.leave_pairs(c,x,m,h,y)
        direct=[]
        for i,j in combinations(np.unique(h),2):
            ok=(h!=i)&(h!=j)
            direct.append(np.linalg.lstsq(a[ok],y[ok],rcond=None)[0][-2:])
        np.testing.assert_allclose(z["low"],np.min(direct,0))
        np.testing.assert_allclose(z["high"],np.max(direct,0))
        self.assertEqual(z["n"],190)
        self.assertGreater(u.held(c,x,m,h,y,False)["E"]["gain"],.2)
