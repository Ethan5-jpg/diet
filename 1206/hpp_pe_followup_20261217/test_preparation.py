import unittest
import pe_preparation as pp
import pandas as pd
import numpy as np
from inventory import DAY,PID


class Preparation(unittest.TestCase):
    def test_names(self):
        z=pd.Series(["green beans cooked fresh","UNCooked spinach","sautéed vegetables",
           "salad with roasted eggplant","raw tomato salad","French fries","boiled potatoes",
           "eggplant salad","steamed root vegetables","vegetable soup","fresh tomato",None])
        self.assertEqual(list(pp.classify(z)),["hot","salad","hot","mixed","salad","potato","potato",
            "salad","hot","soup","unknown","unknown"])

    def test_days(self):
        q=pd.DataFrame({k:[2,2,2] if k==PID else ["s"]*3 for k in DAY})
        q["date"]=pd.date_range("2020-01-01",periods=3)
        q=q.assign(energy_kcal=2000.,density=10.)
        a=q.iloc[[0,0,1]].copy()
        a=a.assign(weight_g=[100.,40.,np.nan],kcal=50.,fiber=[3.,1.,2.],
                   short_food_name=["Carrot","Potato","Tomato"],
                   product_name=["Oven-roasted carrot","boiled potato","Salad"])
        b,_=pp.table(q,a)
        self.assertAlmostEqual(b.hot_fiber.iloc[0],.5)
        self.assertAlmostEqual(b.all_fiber.iloc[0],1.)
        self.assertAlmostEqual(b.hot_days.iloc[0],1./3)
        self.assertAlmostEqual(b.hot_weight.iloc[0],100./3)
        self.assertTrue(np.isnan(b.salad_weight.iloc[0]))
        self.assertEqual(pp.table(q,a,"short")[0].hot_fiber.iloc[0],0.)
