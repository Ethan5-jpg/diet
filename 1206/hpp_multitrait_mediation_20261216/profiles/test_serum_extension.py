import unittest
import numpy as np
import pandas as pd
import serum_extension as h


class ExtensionTests(unittest.TestCase):
    def test_dates_without_diary(self):
        day=pd.Timestamp("2019-04-17")
        t=pd.DataFrame({"gut_date":day,"question":day-pd.Timedelta(days=35)},index=[2,4,6])
        z=pd.DataFrame({h.PID:[2,2,2,2,4,4,6,6],
                        "date":day+pd.to_timedelta([-30,-1,90,103,89,1095,0,1096],unit="d"),
                        "tg":np.arange(8)+2.})
        a=h.windows(t,z,"tg")
        self.assertEqual(a.loc[2,"stool"],3.)
        self.assertEqual(a.loc[2,"later"],4.)
        self.assertEqual(a.loc[4,"later"],7.)
        self.assertTrue(a.loc[6].isna().all())
        self.assertEqual(len(h.TARGETS),len(set(h.TARGETS)))

    def test_marginal_vs_paired(self):
        zero=pd.Timestamp("2020-11-01")
        rng=np.random.default_rng(563)
        n=135
        t=pd.DataFrame({"gut_date":zero,h.FAM:np.arange(n),"age_calendar_years":rng.uniform(40,70,n),
                        "sex_code":rng.integers(2,size=n),"x_predicted":rng.normal(size=n),
                        "micro":rng.normal(size=n)})
        z=pd.DataFrame({"later":rng.uniform(1,20,n),"stool":rng.uniform(1,20,n),
                        "later_date":zero+pd.Timedelta(days=90),"stool_date":zero-pd.Timedelta(days=10)})
        z.loc[:39,"stool"]=np.nan
        self.assertEqual(h.fit(t,z,"tg")["n"],135)
        r=h.fit(t,z,"tg",True)
        self.assertEqual(r["n"],95)
        self.assertIn("change",r["tests"])
        z.loc[40:,"stool_date"]=zero
        with self.assertRaises(ValueError):
            h.fit(t,z,"tg",True)
