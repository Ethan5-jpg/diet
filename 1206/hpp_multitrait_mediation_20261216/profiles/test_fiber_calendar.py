import unittest
import fiber_calendar as f
from inventory import PID,FAM
import numpy as np
import pandas as pd


class Dates(unittest.TestCase):
    def setUp(self):
        self.day=pd.Timestamp("2020-01-01")
        self.d=pd.DataFrame({"first":self.day,"last":self.at(8),
            "gut_date":[self.at(10),self.at(8),self.at(10)],"days":[6,6,2],
            "fiber":10.,FAM:[1,2,3]},index=[101,102,103])

    def at(self,i):
        return self.day+pd.Timedelta(i,unit="D")

    def test_pre_and_post(self):
        days=[-731,-730,-1,0,8,10,99,100,1105,1106]
        t=pd.DataFrame({PID:101,"date":[self.at(k) for k in days],"v":days})
        t=pd.concat([t,t.assign(**{PID:102}),t.assign(**{PID:103})])
        z=f.windows(self.d,t,"v")
        self.assertEqual(z.loc[101,["diary","stool","later"]].tolist(),[-1,8,100])
        self.assertTrue(z.iloc[1:].isna().all().all())
        z=f.windows(self.d,t[~t.v.isin([-1,100])],"v")
        self.assertEqual(z.loc[101,["diary","later"]].tolist(),[-730,1105])

    def test_duplicate_selection(self):
        t=pd.DataFrame({PID:101,"date":[self.at(i) for i in (101,101,102,102)],
                        "a":[1.,2.,3.,3.],"b":[4.,4.,5.,6.]})
        with self.assertRaises(ValueError):
            f.windows(self.d,t,"a")
        z=f.daily(t,["a","b"])
        self.assertEqual(f.windows(self.d,z,"a").later.loc[101],3.)
        self.assertEqual(f.windows(self.d,z,"b").later.loc[101],4.)

    def test_glucose_must_fit_entire_window(self):
        d=self.d.assign(meanCGM=1.,startCGM=self.at(-5),endCGM=self.at(1),device="D1",
                        wave2_meanCGM=2.,wave2_startCGM=self.at(99),
                        wave2_endCGM=self.at(108),wave2_device="D2")
        z=f.cgm_windows(d,"meanCGM")
        self.assertTrue(z.diary.isna().all() and z.later.isna().all())
        self.assertEqual(z.stool.loc[101],1.)
        d["wave2_startCGM"]=self.at(100)
        z=f.cgm_windows(d,"meanCGM")
        self.assertEqual(z.later.loc[101],2.)
        self.assertEqual(z.later_device.loc[101],"D2")
        d["wave2_endCGM"]=self.at(1106)
        self.assertTrue(f.cgm_windows(d,"meanCGM").later.isna().all())
