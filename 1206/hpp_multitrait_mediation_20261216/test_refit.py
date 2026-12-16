"""Verify paired family refits independently of the archived coefficients."""
import unittest

import numpy as np

from inventory import FAM
from paths import paired, path
from refit import NAMES, TARGETS, evaluate, prepare, resample, ridge
from scores import EPS, confounders, train_score
from test_paths import sample


class Refit(unittest.TestCase):
    def test_original_ridge_on_resampled_rows(self):
        d = sample(650)
        rng = np.random.default_rng(14)
        a = rng.dirichlet(np.full(53, .5), len(d))
        a[:, 0] = 0.
        rows = resample(d[FAM].to_numpy(), rng)
        c = confounders(d, np.ones(len(d), bool))
        x = d[["x", "m"]].to_numpy()[rows]
        i, coef = ridge(x, c[rows], np.log(a[rows]+EPS), a[rows] > 0)
        self.assertEqual(i.min(), 1)
        for j in range(2):
            p = train_score(a[rows], x[:, j], c[rows])
            np.testing.assert_allclose(p["coef"], coef[:, j], atol=1.e-12)

    def test_test_family_refit_matches_path(self):
        d = sample(850)
        rng = np.random.default_rng(161)
        d["fiber"], d["gut_fiber"] = d.x, d.m
        d["upf"], d["gut_upf"] = d.m, -d.x
        for y, x, m in TARGETS:
            if y != "meanCGM":
                d[y] = d.y+2*rng.normal(size=len(d))
                d.loc[rng.random(len(d)) < .14, y] = np.nan
        g, data = prepare(d)
        rows = resample(g, np.random.default_rng(33))
        np.testing.assert_array_equal(np.bincount(rows, minlength=len(d))[::2],
                                      np.bincount(rows, minlength=len(d))[1::2])
        v = d[["gut_fiber", "gut_upf"]].to_numpy()
        z = evaluate((g, data), v, np.random.default_rng(33))
        r = dict(zip(NAMES, z, strict=True))
        t = d.iloc[rows].reset_index(drop=True)
        self.assertAlmostEqual(r["fatmass"], path(t, "fiber", "gut_fiber", "fatmass")["ab"])
        self.assertAlmostEqual(r["mag"], path(t, "upf", "gut_upf", "mag", device=True)["ab"])
        self.assertAlmostEqual(r["gap"], paired(t, "fiber", "gut_fiber", "fatmass", draws=17)["gap"])


if __name__ == "__main__":
    unittest.main()
