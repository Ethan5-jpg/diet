import unittest

import numpy as np
import pandas as pd

from pressure_check import FULL, future, observations, visit
from test_later_score import dated


class Postures(unittest.TestCase):
    def test_sessions(self):
        t = dated().assign(role="reserved", holdout=0., oral_fiber=lambda d: d.x+d.m)
        rng = np.random.default_rng(56)
        for k in FULL:
            t[k] = rng.normal(size=len(t))
        for v in ["base", "wave2"]:
            key = v+"_"
            t[key+"lyingDBP"] = 75+t.y+rng.normal(size=len(t))
            t[key+"dbp"] = 79+t.y+rng.normal(size=len(t))
            for b in ["dbp_date", "lyingDBP_date", "lyingDBP_end"]:
                t[key+b] = t[key+"fatmass_date"]
            t.loc[1, key+"lyingDBP_end"] += pd.Timedelta(days=1)
            t.loc[2, key+"dbp"] = 0.
            t = observations(t, v)
        self.assertEqual(t.base_day.count(), len(t)-2)
        t.loc[6, "bmi"] = np.nan
        z = visit(t, "reserved", 123, 5)
        self.assertEqual(z["estimates"]["oral_fiber_same_lying"]["n"], len(t)-3)
        self.assertEqual(len(z["estimates"]), 32)
        f = future(t, "holdouts", 125, 5)
        self.assertEqual(len(f["estimates"]), 12)
        self.assertEqual(f["n"], len(t)-2)


if __name__ == "__main__":
    unittest.main()
