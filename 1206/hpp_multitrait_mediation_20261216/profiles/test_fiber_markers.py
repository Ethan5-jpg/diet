import unittest
import fiber_markers as m
import pandas as pd
import numpy as np


class Markers(unittest.TestCase):
    def test_same_day(self):
        a=pd.DataFrame({"stool":[75.,80.],"stool_date":[3,1],"later":[89.,75.],"later_date":[59,60]})
        b=pd.DataFrame({"stool":[150.,150.],"stool_date":[2,1],"later":[165.,170.],"later_date":[59,60]})
        cal={"waist":a,"height":b,"ecg_hr":a,"pulse":b}
        early,_=m.dated(cal,"waist_height","entry")
        self.assertTrue(np.isnan(early.iloc[0]))
        late,_=m.dated(cal,"two_hr","later")
        self.assertEqual(late.iloc[0],127.)

    def test_same_path_and_tests(self):
        r={k:dict(pooled={"joint":.00005,"p":.002},replication=None) for k in m.READINGS}
        m.correct({"a":r})
        p=r["profile"]["pooled"]
        self.assertAlmostEqual(p["rank_holm"],.96)
        self.assertAlmostEqual(p["path_holm"],.006)
        p["joint"]=.02
        with self.assertRaises(ValueError):
            m.correct({"a":r})
