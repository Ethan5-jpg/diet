import unittest
import numpy as np
import pandas as pd
import dxa_regions as d
import external_panels as e


class Additional(unittest.TestCase):
    def test_subtraction(self):
        n=172
        rng=np.random.default_rng(11903)
        x,h,first,other=rng.normal(size=(4,n))
        g=np.arange(n)//2
        c=np.c_[np.ones(n),rng.normal(size=n)]
        r=d.joint(c,x,h,g,first,first+other*.2+x*h)
        self.assertAlmostEqual(r["difference"]["beta"],1.,delta=.1)

    def test_calibration(self):
        y=np.linspace(1,10,112)
        v=y.copy()
        v[2:6]=np.nan
        a=e.match_stats(y,v,np.arange(112)//2)
        self.assertAlmostEqual(a["r2"],1.)
        self.assertEqual(a["nf"],54)


if __name__=="__main__":
    unittest.main()
