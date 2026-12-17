import unittest
import pe_core as p
import pe_sources as src
import pe_history as hh
import pandas as pd
import numpy as np


class Foods(unittest.TestCase):
    def test_categorical(self):
        self.assertEqual(hh.valid_type([-1,3,np.nan,2]).tolist(),[3.,2.])
        self.assertEqual(len(hh.valid_type(None)),0)
        self.assertTrue(hh.split_fields(["bread","bread3","cereal2"])["bread"].tolist()==[True,True,False])

    def test_disjoint(self):
        y=pd.Series(["Vegetables","Nuts, seeds, and products","Bread_wholewheat","other"])
        self.assertEqual(src.categorize(y,src.GROUPS).tolist(),["veg","nuts","whole","remaining"])
        with self.assertRaises(ValueError):
            src.categorize(y,{"a":["x"],"b":["x"]})

    def test_equal_days(self):
        t=pd.DataFrame(index=[4])
        d=pd.DataFrame({p.PID:4,"cohort":"10k","research_stage":"test",
                         "date":pd.date_range("2020-01-01",periods=3),
                         "fiber_g":[3.,10.,0.],"energy_kcal":[1000.,2000.,1000.]})
        e=d[p.DAY].copy()
        e["category"]=["Vegetables","Fruits","Other"]
        e["fiber"]=d.fiber_g
        e["kcal"]=d.energy_kcal
        for k in src.rec.MACRO:
            e[k]=1.
        v=src.source_table(t,d,e)
        self.assertAlmostEqual(v.fiber_veg.iloc[0],1.)
        self.assertAlmostEqual(v.fiber_plant4.iloc[0],8/3)
        self.assertAlmostEqual(v.kcal_remaining.iloc[0],100.)
