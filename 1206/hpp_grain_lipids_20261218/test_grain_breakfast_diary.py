import unittest
import numpy as np
import pandas as pd
import grain_breakfast_diary as b


class Checks(unittest.TestCase):
    def test_subset(self):
        v=dict(t=pd.DataFrame({"y0":pd.date_range("2020-02-02",periods=4),
                               "y1":pd.date_range("2022-04-02",periods=4)}),
               basic=np.ones((4,3)))
        t=v["t"].iloc[[3,1]]
        q=t.assign(kcal=2000,days=6,start=t.y1)
        x=np.ones((4,2))
        x[3,0]=np.nan
        idx,a=b.plans(v,t,q,{b.b.LIPID:x,"pc_other":x})
        self.assertEqual(idx.tolist(),[3,1])
        np.testing.assert_equal(a["expanded"][:,-2:],[[0,1],[1,1]])
