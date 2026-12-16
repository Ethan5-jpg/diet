"""Check visit order, pairing and reproducible paired bootstraps with simulated rows."""
import unittest

import numpy as np
import pandas as pd

from later_score import compare, paired_data
from paths import path
from test_paths import sample


def dated():
    d = sample()
    d["fiber"] = d.x
    d["gut_fiber"] = d.m
    d["r_gut_fiber"] = d.m
    d["last"] = d["first"] + pd.Timedelta(days=5)
    d["gut_date"] = d["last"] + pd.Timedelta(days=10)
    d["r_gap"] = 405 + np.arange(len(d)) % 70
    d["r_gut_date"] = d["gut_date"] + pd.to_timedelta(d.r_gap, unit="D")
    d["base_fatmass_date"] = d["first"] - pd.Timedelta(days=2)
    d["wave2_fatmass_date"] = d["gut_date"] + pd.Timedelta(days=340)
    d["base_fatmass"] = d.y
    d["wave2_fatmass"] = d.y + np.random.default_rng(354).normal(size=len(d))
    return d


class TwoStools(unittest.TestCase):
    def test_strict_boundaries(self):
        d = dated()
        d.loc[0, "last"] = d.loc[0, "gut_date"]
        d.loc[1, "base_fatmass_date"] = d.loc[1, "gut_date"]
        d.loc[2, "wave2_fatmass_date"] = d.loc[2, "r_gut_date"]
        d.loc[3, "r_gut_fiber"] = np.nan
        d.loc[4, "wave2_fatmass_date"] = d.loc[4, "gut_date"] + pd.Timedelta(days=89)
        d.loc[5, "r_gap"] = 364
        d.loc[6, "wave2_fatmass_date"] = d.loc[6, "gut_date"] + pd.Timedelta(days=90)
        t, _, _ = paired_data(d, "fatmass")
        self.assertEqual(list(t.index), list(range(6, len(d))))

    def test_equal_scores(self):
        t, x, m = paired_data(dated(), "fatmass")
        v = compare(t, x, m, [], 37, 12)
        for diff in v["differences"].values():
            self.assertEqual(diff["value"], 0.)
            self.assertEqual(diff["simultaneous"], [0., 0.])
        z = path(t, x, m, "y2", extra=["r_gap", "y0"], draws=37, seed=12)
        self.assertAlmostEqual(v["stages"]["before"]["adjusted"]["ab"], z["ab"])
        self.assertIn("status", compare(t.iloc[:70], x, m, [], 20, 2))


if __name__ == "__main__":
    unittest.main()
