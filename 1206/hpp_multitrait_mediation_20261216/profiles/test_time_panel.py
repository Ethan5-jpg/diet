from unittest import TestCase
import time_panel as t
import numpy as np
import pandas as pd
from test_sweep import cohort


class TimePanel(TestCase):
    def test_windows(self):
        d=pd.DataFrame({"first":pd.to_datetime(["2021-01-03"]),"gut_date":pd.to_datetime(["2021-01-20"])},
                       index=[50])
        days=[d["first"].iloc[0]-pd.Timedelta(i,"D") for i in (0,1,3,730,731)]
        days.extend([d.gut_date.iloc[0]+pd.Timedelta(i,"D") for i in (89,90,1095,1096)])
        a=pd.DataFrame({t.PID:50,"date":days,"tg":np.arange(1.,10.),"hdl":2.,"glu":9.})
        a.loc[2,"hdl"]=np.nan
        z=t.pairs(d,a)
        self.assertEqual(z.loc[50,"past_count"],2)
        self.assertEqual(z.loc[50,"future_count"],2)
        self.assertAlmostEqual(z.loc[50,"past_tg_over_hdl"],.5*np.log(2))
        b=t.pairs(d,a,closest=True)
        self.assertEqual(b.loc[50,"past_tg_over_hdl"],0.)
        self.assertEqual(b.loc[50,"future_tg"],np.log(7))
        a.loc[[6,7],"glu"]=0.
        self.assertEqual(len(t.pairs(d,a)),0)
        with self.assertRaisesRegex(ValueError,"duplicate"):
            t.pairs(d,pd.concat([a,a]))

    def test_changes(self):
        r=np.random.default_rng(1239)
        n=400
        d,_=cohort(n,115)
        d["role"]="outside"
        d["holdout"]=1.
        for wave in ("past","future"):
            d[wave+"_count"]=r.integers(1,6,n)
            d[wave+"_lag"]=r.integers(90,600,n)
            for k in t.OUTCOMES:
                d[wave+"_"+k]=2*d.gut_fiber+r.normal(size=n)
                d[wave+"_nearest_"+k]=d[wave+"_"+k]+r.normal(size=n)
        v=t.effect(d,1312)
        self.assertEqual(v["tests"],144)
        self.assertTrue(v["critical"]>1.96)
        self.assertTrue(all(row["holm"]>=row["p"] for row in v["records"]))
        self.assertTrue(all(row["ab"]>0 for row in v["records"]
                            if row["x"]=="fiber" and row["clock"]=="average"))
        d.loc[4,"role"]="discovery"
        with self.assertRaisesRegex(ValueError,"held-out"):
            t.effect(d,3)
