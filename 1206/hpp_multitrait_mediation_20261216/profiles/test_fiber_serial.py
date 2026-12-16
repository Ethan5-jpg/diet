import unittest
import fiber_serial as s
import numpy as np
import pandas as pd


class SerialTests(unittest.TestCase):
    def test_path_products(self):
        n=2300
        v=np.random.default_rng(3500).normal(size=(5,n))
        x=v[0]
        m=x*.5+v[1]
        lab=-.4*m+v[2]
        y=.7*lab-.4*m+.1*x+v[3]
        z=s.chain(np.column_stack([np.ones(n),v[4]]),x,m,lab,y,np.arange(n)//2)
        self.assertAlmostEqual(z["gut_then_lab"]["value"],-.14,delta=.04)
        self.assertAlmostEqual(z["gut_without_lab"]["value"],-.20,delta=.05)
        self.assertAlmostEqual(z["gut_to_dxa"]["value"],
            z["gut_then_lab"]["value"]+z["gut_without_lab"]["value"])

    def test_exact_lags_and_day_pair(self):
        day=pd.Timestamp("2020-08-01")
        t=pd.DataFrame({"first":[day-pd.Timedelta(days=10)],"gut_date":[day]},index=["fake"])
        dates=pd.to_timedelta([-12,-11,-10,89,90,91,92],unit="D")+day
        z=pd.DataFrame({s.PID:["fake"]*7,"date":dates,"glu":1.,"tg":[1,2,3,4,0,6,7]})
        ref=pd.Series([day+pd.Timedelta(days=181)],index=t.index)
        a,b=s.dates(t,z,ref)
        self.assertEqual(a.iloc[0].tg,2)
        self.assertEqual(b.iloc[0].tg,6)
        _,before=s.dates(t,z,ref-pd.Timedelta(days=1))
        self.assertTrue(before.date.isna().all())
