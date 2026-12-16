import io
from contextlib import redirect_stdout
import unittest

import numpy as np
import pandas as pd

from inventory import PID
from meal_compare import DETAIL, FOOD, YS, fit, reduce_person
from paths import paired
from test_paths import sample


class Meals(unittest.TestCase):
    def test_net_versus_total(self):
        d = pd.DataFrame(np.ones((5, len(FOOD))), columns=FOOD)
        d[PID] = 1
        d["day"] = pd.to_datetime(["2020-01-01"]*3+["2020-01-02", "2020-01-03"])
        d["baseline_glucose"] = 95.
        d["net_mean"] = [-5., 2., 3., 15., 15.]
        z = reduce_person(d.to_dict("records"))
        self.assertEqual(z["net"], 6.)
        self.assertEqual(z["day_net"], 10.)
        self.assertEqual(z["post"], 101.)
        with self.assertRaises(ValueError):
            reduce_person(d.iloc[:4].to_dict("records"))

    def test_paired_same_endpoints(self):
        d = sample(680)
        d["role"] = "reserved"
        d["fiber"], d["gut_fiber"] = d.x, d.m
        d["fatmass"] = d.y
        rng = np.random.default_rng(209)
        for k in [*DETAIL, *YS[2:], "upf", "gut_upf"]:
            d[k] = rng.normal(size=len(d))
        d["meal_end"] = d["first"]
        d["gut_date"] = d["first"]+pd.Timedelta(9, unit="D")
        d["meals"] = 6
        with redirect_stdout(io.StringIO()):
            r = fit(d, "reserved", 31, 127)
        base = paired(d, "x", "m", "y", seed=31, draws=127)
        a = r["contrasts"]["fiber_main_meanCGM"]
        np.testing.assert_allclose(a["ci"], base["gap_ci"])
        self.assertEqual(len(r["contrasts"]), 24)
        self.assertEqual(len(r["estimates"]), 28)
        self.assertEqual(r["meals"], 6*len(d))


if __name__ == "__main__":
    unittest.main()
