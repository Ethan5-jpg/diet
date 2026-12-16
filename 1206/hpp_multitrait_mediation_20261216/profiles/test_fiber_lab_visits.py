import unittest
import fiber_lab_visits as v
import numpy as np
import pandas as pd


class Visits(unittest.TestCase):
    def test_select_before_and_after(self):
        t=pd.Timestamp("2021-05-06")
        d=pd.DataFrame({"first":[t-pd.Timedelta(days=10)],"gut_date":[t]},index=["a"])
        r=pd.DataFrame({v.PID:["a"]*6,"date":t+pd.to_timedelta([-10,-11,89,90,150,180],unit="D"),
                        "tg":1.,"glu":[1,1,1,0,1,1]})
        ok,z=v.select(d,r,["tg"],90)
        self.assertTrue(ok.all())
        self.assertEqual((z[0].date.iloc[0]-t).days,-11)
        self.assertEqual((z[1].date.iloc[0]-t).days,90)
        ok,_=v.select(d,r,["tg","glu"],90)
        self.assertFalse(ok.any())

    def test_no_change_in_noisy_repeat(self):
        rng=np.random.default_rng(28)
        n=510
        x=rng.normal(size=n)
        m=.4*x+rng.normal(size=n)
        a=.2*m+rng.normal(size=n)
        raw=np.exp(np.column_stack([a,rng.normal(size=n),a+.00001*rng.normal(size=n)]))
        tests=v.estimates(np.ones((n,1)),x,m,raw,np.arange(n)//2)
        self.assertAlmostEqual(tests["change_pre"]["ab"],0.,delta=1e-5)
        self.assertAlmostEqual(tests["last_cond"]["ab"],0.,delta=1e-5)
