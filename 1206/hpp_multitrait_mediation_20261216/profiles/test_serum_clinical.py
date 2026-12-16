import unittest
import serum_clinical as t
import numpy as np
import pandas as pd


class ClinicalTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(340)
        n=150
        day=pd.Timestamp("2020-03-07")
        v=pd.DataFrame({k:rng.normal(size=n) for k in t.a.SIZE+t.a.RISK+
                        ["ls0_na","ls1_na","ls3_na","edu_na","micro","x_predicted",
                         "full_fiber","full_upf","age_calendar_years"]})
        v["age_calendar_years"]+=56
        v[t.a.SMOKE]="No"
        v[t.a.ALCOHOL]="Never"
        v["sex_code"]=rng.integers(0,2,n)
        v["gut_date"]=day
        v["question"]=day-pd.Timedelta(days=18)
        v[t.FAM]=np.arange(n)
        self.v=v
        self.z=pd.DataFrame({"stool":rng.uniform(10,30,n),"later":rng.uniform(10,30,n),
                             "stool_date":day-pd.Timedelta(days=15),
                             "later_date":day+pd.Timedelta(days=655)})

    def test_matching(self):
        self.v.loc[:14,"bmi"]=np.nan
        self.z.loc[15:44,"stool"]=np.nan
        a=t.subset(self.v,self.z,"tg",False)
        b=t.subset(self.v,self.z,"tg",True)
        self.assertEqual(a["n"],135)
        self.assertEqual(b["n"],105)
        self.assertEqual(list(b["models"]),list(t.SPECS))
        self.assertAlmostEqual(a["scale"],t.clipped(np.log(self.z.later.iloc[15:].to_numpy())).std(ddof=1))
        ref=t.ext.fit(self.v.iloc[45:],self.z.iloc[45:],"tg",True)
        self.assertEqual(b["models"]["plant"],ref["tests"])

    def test_grid(self):
        rows,n=t.estimates(self.v,{k:self.z for k in t.TARGETS})
        self.assertEqual(len(rows["height"]["all"]["models"]),2)
        self.assertEqual(n,246)
        for v in rows.values():
            for r in v["pair"]["models"].values():
                self.assertTrue(r["change"]["joint"]<=r["change"]["q"]<=r["change"]["holm"]+1.e-9)
