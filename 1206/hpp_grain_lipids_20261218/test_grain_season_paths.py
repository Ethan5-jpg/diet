import unittest
import numpy as np
import pandas as pd
import grain_season_paths as m


class DayTest(unittest.TestCase):
    def test_calendar_preserves_order(self):
        v=dict(t=pd.DataFrame({"y0":pd.date_range("2019-01-01",periods=4),
                              "y1":pd.date_range("2021-02-01",periods=4)}),c=np.ones((4,2)))
        y=np.array([[1,1],[1,np.nan],[np.nan,1],[np.nan,np.nan]])
        out=m.add_calendar(v,{"a":y,"b":y})
        np.testing.assert_equal(out["c"][:,-2:],np.isfinite(y)*2)
        np.testing.assert_equal(out["c"][:,:2],v["c"])
        self.assertEqual(out["c"].shape,(4,10))
        self.assertEqual(v["c"].shape,(4,2))
