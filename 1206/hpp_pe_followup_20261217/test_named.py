import unittest
import numpy as np
import pandas as pd
import pe_named as t


class Names(unittest.TestCase):
    def test_grouping(self):
        s=["Carrots","Tomato and cucumber","Cauliflower salad with oil","Tomatoes",
               "Green bean","Baked potato","Potatoes","Red Pepper","",None]
        d=pd.DataFrame(dict(product_name=s,short_food_name=["Green Onion"]*9+[None]))
        self.assertEqual(list(t.group(d)),["roots","mixed","brassica","tomato","peas_beans",
                    "potato","potato","pepper","allium","other"])

    def test_partition(self):
        q=pd.DataFrame({k:[1,1,2] if k==t.PID else ["A"]*3 for k in t.DAY})
        q["date"]=pd.date_range("2020-01-01",periods=3)
        q=q.assign(density=10.,energy_kcal=1000.)
        a=q.iloc[[0,0,2]].copy().assign(weight_g=[100.,20.,60.],kcal=120.,fiber=[2.,4.,1.],
           product_name=["Cucumber","Roasted tomatoes","Salad"],short_food_name="Food")
        z=t.totals(q,a)
        self.assertAlmostEqual(z["total"].tomato.iloc[0],2.)
        self.assertAlmostEqual(z["unknown"].cucumber.iloc[0],1.)
        self.assertAlmostEqual(z["hot"].tomato.iloc[0],10.)
        self.assertTrue(np.allclose(z["total"].sum(1),[3.,1.]))
