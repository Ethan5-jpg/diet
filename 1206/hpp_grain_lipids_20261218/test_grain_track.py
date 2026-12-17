import unittest
import grain_track as s
import numpy as np
import pandas as pd


class TimingTest(unittest.TestCase):
    def test_strict_order(self):
        q=pd.DataFrame({"question":pd.to_datetime(["2019-01-01","2019-01-02","2019-01-03"]),
                        "repeat_form":False,"nfood":100})
        days=pd.DataFrame({s.PID:q.index,"date":pd.Timestamp("2019-01-02")})
        good=s.before(q,days,q,q.question+pd.Timedelta(days=10))
        self.assertEqual(good.tolist(),[True,False,False])

    def test_no_rare_support(self):
        self.assertIsNone(s.fit(np.ones((100,1)),np.r_[np.ones(12),np.zeros(88)],
                                np.ones((100,2)),np.arange(100)))
