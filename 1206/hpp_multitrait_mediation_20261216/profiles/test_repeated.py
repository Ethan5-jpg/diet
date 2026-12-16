import unittest
import numpy as np
import pandas as pd
import repeated as r
from test_sweep import cohort


class Visits(unittest.TestCase):
    def test_daily_reconstruction(self):
        days=pd.DataFrame({r.PID:[1]*6,"cohort":"10k","research_stage":[r.INIT]*3+[r.AWAY]*3,
                           "date":pd.date_range("2020-06-01",periods=6), "energy_kcal":1800.,
                           "energy_eligible":True,"fiber_eligible":True,"fiber_g":18.,
                           "UPF_lower_pp":30.,"UPF_upper_pp":39.})
        events=days[r.DAY].copy()
        events["qc_primary_eligible"]=True
        events["calories_kcal_clean"]=1800.
        events["carbohydrate_g_clean"]=225.
        events["protein_g_clean"]=90.
        events["sodium_mg_clean"]=900.
        events.loc[0,"sodium_mg_clean"]=np.nan
        v=r.daily(days,events)
        self.assertEqual(len(v),2)
        self.assertTrue(v.fiber.eq(10.).all())
        self.assertTrue(v.carb.eq(50.).all())
        self.assertTrue(v.protein.eq(20.).all())
        self.assertEqual(v.sodium.count(),1)
        self.assertEqual(v.sodium.dropna().iloc[0],500.)
        with self.assertRaisesRegex(ValueError,"diet days"):
            r.daily(pd.concat([days,days]),events)

    def test_partials_and_derivative(self):
        gen=np.random.default_rng(98)
        c=np.column_stack([np.ones(329),gen.normal(size=(329,3))])
        x=r.zscore(gen.normal(size=329))
        z=r.zscore(gen.normal(size=(329,5))+.45*x[:,None])
        v,u=r.slopes(c,x,z)
        p=np.linalg.lstsq(np.column_stack([c,x]),z,rcond=None)[0][-1]
        np.testing.assert_allclose(v,p)
        a,b=r.m.parallel(r.orthogonal(c),x,z,r.zscore(z[:,0]+x))
        np.testing.assert_allclose(a[0],v)
        np.testing.assert_allclose(b[0],u,atol=1.e-12)

    def test_change_grid(self):
        d,y=cohort(370,771)
        g=np.random.default_rng(991)
        d["role"]="reserved"
        d["holdout"]=0.
        for k in r.SHIFT:
            d[k]=g.normal(size=len(d))
        for k in [*r.m.NUTRIENTS,"upf_high"]:
            d["d_"+k]=g.normal(size=len(d))
        scores={k:g.normal(size=(len(d),4)) for k in r.m.DIETS}
        result=r.estimate(d,scores,812)
        self.assertEqual(result["comparisons"],64)
        self.assertTrue(result["critical"]>1.96)
