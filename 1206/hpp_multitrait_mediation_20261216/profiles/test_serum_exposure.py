import unittest
import serum_exposure as e
import numpy as np
import pandas as pd


class ExposureTests(unittest.TestCase):
    def sample(self):
        r=np.random.default_rng(514)
        t=pd.DataFrame(index=range(80))
        t[e.FAM]=np.arange(80)//2
        t["age_calendar_years"]=r.normal(50,10,len(t))
        t["sex_code"]=r.integers(2,size=len(t))
        for k in e.co.FOODS:
            a,b=e.co.fields(k)
            t[a]=r.integers(8,size=len(t)).astype(float)
            t[b]=np.nan
        t.loc[3,"diet_cereal_intake_choice"]=-10
        t["diet_bread_type"]=[np.array([2,3]),np.array([-1]),None,np.array([1])]*20
        t["diet_cereal_type"]=[np.array([1,3,4]),None]*40
        t["repeat_form"]=False
        t["nfood"]=e.co.quantities(t).notna().sum(axis=1)
        t["fiber"]=3*t.diet_fruit_fresh_intake_number+1
        return t

    def test_choices(self):
        t=self.sample()
        v=e.predictors(t)
        self.assertEqual(v.loc[0,"bread3"],1)
        self.assertEqual(v.loc[1,"bread1"],0)
        self.assertEqual(v.loc[2,"cereal3"],1)
        self.assertTrue(np.isnan(v.loc[3,"cereal"]))
        self.assertAlmostEqual(e.predictors(t,"choice").loc[3,"cereal"],np.log(1.5))
        self.assertFalse(set(v)&{"fiber","age_calendar_years","sex_code"})
        self.assertEqual(e.predictors(t,"plants").shape[1],4)

    def test_validation_never_used_to_fit(self):
        t=self.sample()
        train=t.index<60
        a=e.models(t,t,train)
        t.loc[~train,"fiber"]+=100
        t.loc[~train,"diet_bread_intake_number"]+=1000
        b=e.models(t,t,train)
        self.assertEqual(e.stamp(a),e.stamp(b))
        t.loc[61,"nfood"]=3
        t.loc[64,"repeat_form"]=True
        for rule in b.values():
            z=e.predict(t,rule)
            self.assertTrue(np.isfinite(z[train]).all())
            self.assertEqual(z[z.isna()].index.tolist(),[61,64])

    def test_metrics(self):
        t=self.sample()
        r=e.metrics(t,t.fiber,t.fiber)
        self.assertAlmostEqual(r["r2"],1.)
        self.assertAlmostEqual(r["partial"],1.)
        self.assertEqual(r["families"],40)
        r=e.metrics(t,t.fiber.where(t.index<24),t.fiber)
        self.assertNotIn("r",r)
