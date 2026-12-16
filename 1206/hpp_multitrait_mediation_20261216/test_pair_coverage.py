"""Calibrated pair checks with generated observations only."""
import unittest

import numpy as np

from pair_coverage import basis, calibrate, estimate
from paths import path
from test_later_score import dated


class Coverage(unittest.TestCase):
    def test_calibration_conditions(self):
        rng = np.random.default_rng(914)
        a = rng.normal(.2, 1., (250, 8))
        counts = rng.integers(0, 5, len(a))
        w, theta = calibrate(a, counts)
        self.assertAlmostEqual(w.sum(), 1.)
        self.assertEqual(w[counts == 0].sum(), 0.)
        np.testing.assert_allclose(w@a + .05*theta, 0., atol=1.e-7)
        self.assertLess(np.linalg.norm(w@a), np.linalg.norm(counts@a/counts.sum()))
        repeat = np.repeat(a, counts, axis=0)
        w2, theta2 = calibrate(repeat, np.ones(len(repeat)))
        np.testing.assert_allclose(w@a, w2@repeat, atol=1.e-8)

    def test_targets(self):
        d = dated().assign(fatmass=lambda t: t.y)
        std = path(d, "fiber", "gut_fiber", "fatmass", device=True)["ab"]
        for k in ["eligible", "glucose", "fat"]:
            f = estimate(d, k, 9, 123)
            self.assertAlmostEqual(f["rows"]["0.05"]["estimate"][0], std)
            self.assertAlmostEqual(f["rows"]["0.05"]["effective"], len(d))
            z = basis(d, k)
            np.testing.assert_allclose(z.mean(0), 0., atol=1.e-8)
        d.loc[d.meanCGM.gt(d.meanCGM.quantile(.8)), "fatmass"] = np.nan
        z = estimate(d, "glucose", 10, 123)
        self.assertLess(z["paired"], z["target"])
        self.assertLess(z["rows"]["0.05"]["balance"], z["rows"]["0.0"]["balance"])


if __name__ == "__main__":
    unittest.main()
