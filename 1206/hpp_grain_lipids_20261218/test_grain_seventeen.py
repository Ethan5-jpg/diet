import unittest
import glabels as l
import gcohort as h
import gbase as g
import numpy as np
import pandas as pd


class Label(unittest.TestCase):
    def test_mutually_exclusive(self):
        a=pd.DataFrame({"group":["wholebread","bread","side","cereal","side","side","veg","bread"],
            "product_name":["Rye Wheat bread","Pita white","Oats and milk","Granola with oats",
                            "Potatoes","Basmati rice","Potato","roll"],
            "short_food_name":[None]*8})
        seen=l.labels(a)
        self.assertEqual(list(seen),["rye","flat","oats","granola","potato","rice","veg","roll"])
        self.assertEqual(l.labels(a,mode="form").iloc[3],"oats")
        a["fiber"]=1.
        a[g.PID]=1
        a["cohort"]="10k"
        a["research_stage"]="start"
        a["date"]=pd.Timestamp("2019-06-03")
        d=a.iloc[[0]][g.DAY].assign(energy_kcal=2000.,fiber_g=8.,density=4.)
        v=h.survey_sources(pd.DataFrame(index=[1]),d,a)
        self.assertAlmostEqual(v.allgrain.iloc[0],3.5)
        self.assertAlmostEqual(v.nonpotato.iloc[0],3.)
        self.assertAlmostEqual(v.oats_granola.iloc[0],1.)

    def test_window(self):
        t=pd.DataFrame({"gut_date":pd.to_datetime(["2019-06-30","2019-06-29"])},index=[1,2])
        d=pd.DataFrame({g.PID:[1,1,1,2,2,2],"date":list(pd.date_range("2019-06-27",periods=3))*2,
                        "research_stage":g.p.co.FIRST})
        self.assertTrue(l.first_eligible(t,d)[g.PID].eq(1).all())
        self.assertEqual(len(l.first_eligible(t,d)),3)
