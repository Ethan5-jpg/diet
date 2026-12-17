import unittest
import pe_food_follow as feed
import numpy as np
import pandas as pd


class Follow(unittest.TestCase):
    def test_food_contrast(self):
        rng=np.random.default_rng(8173)
        n=410
        a,b,c,d,e=rng.normal(size=(5,n))
        t=pd.DataFrame({"age_calendar_years":40+8*c,"sex_code":rng.integers(2,size=n),
              "y0":pd.Timestamp("2019-01-01")+pd.to_timedelta(rng.integers(0,500,n),unit="D"),
              "log_days":rng.integers(3,8,n),"log_kcal":1800+30*d,feed.FAM:np.arange(n)//2,
              "cooked":a,"uncooked":b,"changed":rng.integers(2,size=n),"PE":e})
        t["gut_date"]=t.y0+pd.Timedelta(days=12)
        q=pd.DataFrame()
        for name in feed.CATEGORIES:
            for tag in feed.prep.METRICS:
                q[name+"_"+tag]=(a if name=="hot" else b)+rng.normal(size=n)*.4
        res=feed.calibration(t,q)
        self.assertGreater(res["hot_weight"]["contrast"]["beta"],.7)
        self.assertLess(res["salad_fiber"]["contrast"]["beta"],-.7)
        for marker in (*feed.p.LABELS,"triad"):
            t[marker]=a+rng.normal(size=n)*.2
        fit=feed.first(t,q)
        self.assertGreater(fit["triad.hot"]["joint"]["beta"],.6)
