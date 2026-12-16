"""Numerical tests for paired multivariate score decompositions."""
import unittest

import numpy as np

from joint import compare, group_products, joint_sample
from paths import path
from test_paths import sample


class Joint(unittest.TestCase):
    def test_full_refit(self):
        rng = np.random.default_rng(168)
        n = 222
        c = np.column_stack([np.ones(n), rng.normal(size=(n, 4))])
        v = rng.normal(size=(n, 6))
        v[:, 2:4] += v[:, :2]*.43
        v[:, 4:6] -= v[:, 2:4]*.38
        g = np.arange(n)//2
        w = rng.multinomial(111, np.full(111, 1./111), size=8)
        r = group_products(c, v, g)(w)
        for j, row in enumerate(w):
            k = np.repeat(np.arange(n), row[g])
            u = v[k]/v[k].std(0)
            x = np.column_stack([c[k], u[:, :2]])
            a = np.linalg.lstsq(x, u[:, 2:4], rcond=None)[0][-2:]
            b = np.linalg.lstsq(np.column_stack([x, u[:, 2:4]]), u[:, 4:], rcond=None)[0][-2:]
            np.testing.assert_allclose(a, r["a"][j], atol=1.e-10)
            np.testing.assert_allclose(b, r["b"][j], atol=1.e-10)
            np.testing.assert_allclose(a@b, r["via"][j].sum(1), atol=1.e-10)
            np.testing.assert_allclose(a@b, r["total"][j]-r["direct"][j], atol=1.e-10)

    def test_same_subjects(self):
        d = sample()
        rng = np.random.default_rng(75)
        d["fiber"], d["gut_fiber"] = d.x, d.m
        d["upf"], d["gut_upf"] = rng.normal(size=(2, len(d)))
        d.loc[:30, "meanCGM"] = np.nan
        info, p, _ = joint_sample(d, ["y", "meanCGM"], [], True, 73, 7)
        anchor = path(d.dropna(subset=["meanCGM"]), "x", "m", "y", device=True)
        self.assertEqual(info["n"], anchor["n"])
        self.assertAlmostEqual(anchor["ab"], p["single"][0, 0, 0])

    def test_insufficient_overlap(self):
        d = sample(199)
        d["fiber"], d["gut_fiber"] = d.x, d.m
        d["upf"], d["gut_upf"] = d.m, d.x
        d.loc[:2, "y"] = np.nan
        z, p, b = joint_sample(d, ["y"], [], False, 7, 81)
        self.assertEqual(z["status"], "low support")
        self.assertIsNone(p)
        self.assertIsNone(b)

    def test_direction(self):
        v = np.array([[[-.10, -.02], [.01, .04]]])
        np.testing.assert_allclose(compare(v), [[.08, -.03, .09, -.02, .11]])


if __name__ == "__main__":
    unittest.main()
