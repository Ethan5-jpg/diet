import unittest
import serum_acquisition as a
import numpy as np
import pandas as pd


class TimingTests(unittest.TestCase):
    def test_clock(self):
        base=pd.Timestamp("2019-10-21")
        end=base+pd.Timedelta(days=730)
        t=pd.DataFrame({"y0":[base],"y1":[end]},index=[3])
        z=pd.DataFrame({a.PID:[3,3],"research_stage":a.VISITS,"collection_date":[base,end]})
        z["collection_timestamp"]=(pd.DatetimeIndex(z.collection_date).tz_localize("Asia/Jerusalem")
                                   +pd.Timedelta(hours=9,minutes=31,seconds=24))
        v=a.hours(t,z)
        self.assertAlmostEqual(v.loc[3,"h0"],9+31/60+24/3600)
        self.assertAlmostEqual(v.loc[3,"h1"],v.loc[3,"h0"])
        z["collection_timestamp"]+=pd.Timedelta(days=1)
        with self.assertRaises(ValueError):
            a.hours(t,z)

    def test_echo(self):
        rng=np.random.default_rng(372)
        day=pd.Timestamp("2020-03-01")
        n=180
        t=pd.DataFrame({k:rng.normal(size=n) for k in
                        ["sos0","sos2","micro","x_predicted","age_calendar_years"]+a.lc.TECH+a.lc.DATES})
        t["sex_code"]=rng.integers(2,size=n)
        t["gut_date"]=day
        t["y1"]=day+pd.Timedelta(days=700)
        t["sd0"]=0.
        t[a.FAM]=np.arange(n)
        r=a.contrast(t,"mean",True,False,False)
        self.assertAlmostEqual(r["imprecision"][0],1.)
        r2=a.contrast(t.iloc[:40],"mean",True,True,True)
        self.assertNotIn("tests",r2)
