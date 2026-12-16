import unittest
import fiber_bridge as b
import pandas as pd
import numpy as np
from inventory import PID


class Panel(unittest.TestCase):
    def test_completeness_and_dates(self):
        now=pd.Timestamp("2020-02-03")
        d=pd.DataFrame({"first":[now],"serum_day":[now+pd.Timedelta(days=4)],
                        "gut_date":[now+pd.Timedelta(days=12)]},index=[10])
        t=pd.DataFrame({PID:10,"date":now+pd.to_timedelta([-100,-2,4,5,101,102,103],unit="D")})
        t[b.ASSAYS]=np.ones((7,4))
        t.loc[2,"tg"]=0
        t.loc[5,"hdl"]=np.nan
        a=b.closest(d,t)
        self.assertEqual(a["aligned"].date.iloc[0],t.date.iloc[1])
        self.assertEqual(a["later"].date.iloc[0],t.date.iloc[-1])
        self.assertEqual(a["prior"].date.iloc[0],t.date.iloc[1])
        t.loc[1,"tc"]=np.nan
        z=b.closest(d,t)
        self.assertTrue(pd.isna(z["near"].date.iloc[0]))

    def test_fit_freeze(self):
        rng=np.random.default_rng(923)
        x=pd.DataFrame(rng.normal(size=(500,4)),columns=b.ASSAYS)
        y=2*x.tg-x.hdl+.2*rng.normal(size=500)
        model=b.train(x.iloc[:320],y.iloc[:320],b.ASSAYS)
        v=b.project(model,x.iloc[320:])
        self.assertGreater(v.corr(y.iloc[320:]),.95)
        u=b.project(model,x.iloc[320:330])
        self.assertTrue(np.allclose(v.iloc[:10],u))
        x.loc[331,"tc"]=np.nan
        self.assertTrue(np.isnan(b.project(model,x).loc[331]))
