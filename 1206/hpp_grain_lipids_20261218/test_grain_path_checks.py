import unittest
import numpy as np
import pandas as pd
from grain_path_checks import choices


class BreadComparisonTest(unittest.TestCase):
    def test_difference(self):
        rng=np.random.default_rng(3)
        v=pd.DataFrame(rng.integers(2,size=(500,5)),
                       columns=["bread","white","brown","whole","other"],dtype=float)
        z=choices(v,"whole")
        y=2*v.whole-.4*v.white+.7*v.brown
        w=np.c_[np.ones(len(v)),z["whole_minus_white"],v.whole]
        self.assertAlmostEqual(np.linalg.lstsq(w,y,rcond=None)[0][-1],2.4)
        keep=np.isfinite(z["exclusive"]).all(1)
        self.assertTrue((v.loc[keep,["white","whole"]].sum(1)==1).all())
        self.assertTrue((v.loc[keep,["brown","other"]].sum(1)==0).all())
