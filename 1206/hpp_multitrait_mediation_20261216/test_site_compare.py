import unittest

import numpy as np
import pandas as pd

from paths import design, path
from site_compare import estimate
from test_later_score import dated


class Sites(unittest.TestCase):
    def test_paired_and_simultaneous(self):
        d = dated().assign(gut_lag=10, oral_lag=10)
        rng = np.random.default_rng(78)
        d["oral_date"] = d.gut_date
        for k in ["gut_shannon", "oral_fiber", "oral_shannon"]:
            d[k] = rng.normal(size=len(d))+.35*d.gut_fiber
        d.loc[5, "oral_fiber"] = np.nan
        d.loc[7, "oral_date"] += pd.Timedelta(days=15)
        args = ("fiber", "y")
        z = estimate(d, *args, "both", [], 47, 521)
        self.assertEqual(z["n"], len(d)-1)
        self.assertEqual(estimate(d, *args, "close", [], 10, 41)["n"], len(d)-2)
        self.assertEqual(estimate(d, *args, "gut", [], 10, 41)["n"], len(d))
        m = list(z["scores"])
        t, c, v, g, raw = design(d, "fiber", m[0], m[1:]+["y"])
        coef = np.linalg.lstsq(np.column_stack([c, v[:, :-1]]), v[:, -1], rcond=None)[0][-len(m):]
        for k, pred in zip(m, coef, strict=True):
            r = path(t, "fiber", k, "y", draws=47, seed=521)
            val = z["scores"][k]
            self.assertAlmostEqual(r["ab"], val["ab"])
            np.testing.assert_allclose(r["ci_ab"], val["ci"])
            self.assertAlmostEqual(r["a"]*pred, val["parallel"])
        self.assertIn("status", estimate(d.iloc[:180], *args, "both", [], 12, 345))


if __name__ == "__main__":
    unittest.main()
