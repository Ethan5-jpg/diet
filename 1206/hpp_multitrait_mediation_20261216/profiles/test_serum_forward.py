import unittest
from unittest.mock import patch
import serum_forward as m
import numpy as np
import pandas as pd


class ForwardTests(unittest.TestCase):
    def sample(self):
        r=np.random.default_rng(525)
        n=256
        v=pd.DataFrame(index=pd.Index(range(1000,1000+n),name=m.PID))
        v[m.PID]=v.index
        v[m.FAM]=np.arange(n)//2
        v["sex_code"]=r.integers(2,size=n)
        v["age_calendar_years"]=r.normal(55,10,n)
        v["gut_date"]=pd.Timestamp("2019-10-01")+pd.to_timedelta(r.integers(100,size=n),unit="d")
        v["question"]=v.gut_date-pd.Timedelta(days=34)
        v["y0"]=v.gut_date-pd.Timedelta(days=10)
        v["y1"]=v.gut_date+pd.to_timedelta(r.integers(530,700,size=n),unit="d")
        v["nfood"]=5
        v["repeat_form"]=False
        v["x_predicted"]=r.normal(size=n)
        v["micro"]=v.x_predicted+r.normal(size=n)
        v["serum0"]=r.normal(size=n)
        v["serum1"]=v.serum0+.5*v.micro+r.normal(size=n)
        return v

    def test_common_scale(self):
        t=self.sample()
        self.assertTrue(m.selected(t).all())
        w=m.estimate(t)
        self.assertEqual(w["families"],128)
        z=w["tests"]
        self.assertAlmostEqual(z["change"]["ab"],z["follow"]["ab"]-z["prior"]["ab"])
        self.assertLess(z["conditioned"]["holm"],.01)
        self.assertNotIn("holm",z["prior"])
        t.loc[1000,"serum0"]=np.nan
        t.loc[1001,"question"]=t.loc[1001,"gut_date"]
        self.assertEqual(m.selected(t).sum(),len(t)-2)

    def test_raw_orientation_and_date(self):
        t=self.sample().iloc[:4]
        u=t[[m.PID]].reset_index(drop=True)
        u["cohort"]="10k"
        v=pd.concat([u.assign(research_stage=k,collection_date=t[col].to_numpy(),
                               val=np.arange(4)+diff) for k,col,diff in
                     [(m.co.FIRST,"y0",0),(m.co.AWAY,"y1",10)]],ignore_index=True)
        with patch.object(m,"read",return_value=v.sample(frac=1,random_state=1)):
            a,b=m.paired(t,["lipid:val"])
            self.assertTrue(a.index.equals(t.index))
            self.assertTrue((b-a==10).all().all())
        v.loc[0,"collection_date"]+=pd.Timedelta(days=1)
        with patch.object(m,"read",return_value=v),self.assertRaises(ValueError):
            m.paired(t,["lipid:val"])

    def test_tiny(self):
        self.assertNotIn("tests",m.estimate(self.sample().iloc[:20]))
