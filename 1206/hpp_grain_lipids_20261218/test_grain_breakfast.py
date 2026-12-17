import unittest
import pandas as pd
import numpy as np
import grain_breakfast as b


class CoverageTest(unittest.TestCase):
    def test_target_not_counted(self):
        t=pd.DataFrame({"y0":pd.date_range("2019-06-01",periods=3),"y1":pd.date_range("2021-09-01",periods=3)})
        v=dict(c=np.ones((3,2)),basic=np.ones((3,1)),t=t)
        x=np.array([[1,1],[1,np.nan],[np.nan,1]])
        a=b.controls(v,{"pc_1":x,"pc_2":x,"fa_3":x},"pc_1")
        np.testing.assert_equal(a["both"][:,-2:],np.isfinite(x)*2)
        np.testing.assert_equal(a["other_classes"][:,-2:],np.isfinite(x)*1)
        np.testing.assert_equal(a["late_only"][:,-1],np.isfinite(x[:,1])*2)
