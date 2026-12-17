import pe_core as p
import pe_reference as ref
import pe_vegetable as veg
import numpy as np
import pandas as pd
import unittest


class Vegetables(unittest.TestCase):
    def test_window(self):
        dates=pd.date_range("2021-01-01",periods=6)
        t=pd.DataFrame({"gut_date":[dates[5]],"y0":[dates[1]]},index=[1])
        q=pd.DataFrame({p.PID:1,"research_stage":p.co.FIRST,"date":dates,"density":10.,
                       "energy_kcal":2000.,"veg":2.,"vf":[8.,4.,2.,1.,0.,3.]})
        ok=ref.eligible(t,q)
        self.assertEqual(ok.tolist(),[False,False,True,True,True,False])
        a=veg.means(t,q.loc[ok])
        self.assertEqual(a.days.iloc[0],3)
        self.assertAlmostEqual(a.fiber.iloc[0],1.)
        self.assertAlmostEqual(a.other.iloc[0],9.)
        self.assertAlmostEqual(a.share.iloc[0],.1)

    def test_time_control(self):
        n=230
        rng=np.random.default_rng(881)
        v=pd.DataFrame({k:rng.normal(size=n) for k in ("PE","log_days","model","triad",*p.LABELS,
                 "cooked","uncooked","log_density","log_fiber","log_other")})
        v[p.FAM]=np.arange(n)
        v["changed"]=rng.binomial(1,.5,n)
        v["age_calendar_years"]=rng.normal(51,5,n)
        v["sex_code"]=rng.binomial(1,.6,n)
        v["log_kcal"]=1800.
        v["independent"]=False
        v["y0"]=pd.date_range("2021-01-01",periods=n)
        v["question"]=v["y0"]
        v["gut_date"]=v["y0"]+pd.Timedelta(days=30)
        v["PE"]+=v.changed*v.triad*v.log_fiber*2.
        table,_=ref.analyze(v)
        self.assertEqual(len(table),24)
        self.assertLess(table["all.log_fiber.triad"]["gap"]["holm"],.05)
