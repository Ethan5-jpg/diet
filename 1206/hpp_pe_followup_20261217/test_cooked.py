import unittest
import pe_core as p
import pe_calendar as cal
import pe_cooked as cook
import numpy as np
import pandas as pd


class Raw(unittest.TestCase):
    def test_untagged(self):
        stamp=pd.date_range("2025-06-01 09:00",periods=4,freq="3h")
        v=pd.DataFrame({p.PID:7,"cohort":"10k","collection_date":stamp.normalize(),
            "collection_timestamp":stamp.tz_localize("Asia/Jerusalem"),"local_timestamp":stamp,
            "calories_kcal":250.,"weight_g":125.,"dietary_fiber_g":3.,"food_id":np.arange(4)})
        out=cal.aggregate(v)
        self.assertTrue(out.strong.all())
        self.assertFalse(cal.aggregate(pd.concat([v,v])).strong.any())
        v.loc[1,"weight_g"]=5000.
        self.assertEqual(len(cal.aggregate(v)),0)

    def test_contrasts(self):
        rng=np.random.default_rng(23)
        n=157
        g=np.arange(n)//2
        x,u,z,a=rng.normal(size=(4,n))
        d=rng.binomial(1,.5,n).astype(float)
        c=np.c_[np.ones(n),a]
        y=rng.normal(size=n)-2*x*d*z
        row=cook.both(c,x,u,z,d,y,g)
        self.assertLess(row["contrast"]["beta"],-1.4)
        self.assertAlmostEqual(row["own"]["beta"]-row["alt"]["beta"],row["unique"]["beta"])
        out=cook.fit_influence(c,x,z,d,y,g)
        self.assertAlmostEqual(row["cooked"]["beta"],out["ordinary"]["beta"])
        self.assertLess(out["huber"],-1.4)
        self.assertLessEqual(out["effective"],g.max()+1)
