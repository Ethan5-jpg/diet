import unittest

import numpy as np
import pandas as pd

from specificity import (FAM, bootstrap, boot_matrix, design, evaluate, project_all,
                         rotation, tracking, train)
from test_body_score import setup


def example():
    t, ab = setup()
    rng = np.random.default_rng(82)
    t["r_ordered"] = t.role.eq("reserved")
    t["holdout"] = 0.
    t["r_kcal"], t["r_days"] = 2100+rng.normal(size=len(t)), 6+rng.integers(0, 3, len(t))
    t["r_gap"] = rng.integers(400, 900, len(t))
    t["r_first"] = t["first"]+pd.to_timedelta(t.r_gap, unit="D")
    t["gut_fiber"], t["gut_upf"] = t.m, t.y
    for k in ["fiber", "upf", "gut_fiber", "gut_upf"]:
        t["r_"+k] = t[k]+rng.normal(size=len(t))
    later = ab[t.r_ordered]*rng.lognormal(size=(t.r_ordered.sum(), ab.shape[1]))
    return t, ab, later/later.sum(1, keepdims=True)


class Specificity(unittest.TestCase):
    def test_match_and_antithetic_pairs(self):
        rng = np.random.default_rng(255)
        z = rng.normal(size=(210, 24))
        z[:, -1] = z[:, 0]-z[:, 1]
        x, u, v = rng.normal(size=210), rng.normal(size=24), rng.normal(size=24)
        refs, audit = rotation(z, x, u, v, 11, 7)
        self.assertEqual(audit["design_rank"], 23)
        self.assertEqual(refs.shape, (24, 14))
        zref, zv, zu = z@refs, z@v, z@u
        np.testing.assert_allclose(zref.T@x, zv@x, atol=1.e-9)
        np.testing.assert_allclose(zref.T@zu, zv@zu, atol=1.e-9)
        np.testing.assert_allclose(((zref-x[:, None])**2).sum(0), ((zv-x)**2).sum(), atol=1.e-8)
        center = (zref[:, :7]+zref[:, 7:])/2
        np.testing.assert_allclose(center, np.broadcast_to(center[:, :1], center.shape), atol=1.e-8)
        with self.assertRaises(ValueError):
            rotation(z, x, u, u, 11, 7)

    def test_no_test_labels_or_overlap(self):
        t, a, later = example()
        te = t.r_ordered
        y, m, info = project_all(t, a, later, "fiber", 15, 6)
        self.assertEqual(m.shape, (te.sum(), 14))
        t.loc[te, ["fiber", "bmi", "height", "waist", "fatmass", "upf", "meanCGM"]] += 1000
        yy, mm, _ = project_all(t, a, later, "fiber", 15, 6)
        np.testing.assert_allclose(m, mm)
        np.testing.assert_allclose(y[["du", "dv"]], yy[["du", "dv"]])
        with self.assertRaises(ValueError):
            train(t, a, "fiber", 15)
        t.loc[te, FAM] = t.loc[~te, FAM].iloc[0]
        with self.assertRaises(ValueError):
            project_all(t, a, later, "fiber", 15, 6)

    def test_paired_and_change(self):
        t, a, later = example()
        sub, scores, info = project_all(t, a, later, "fiber", 15, 6)
        z = [evaluate(sub, scores, "reserved", "fiber", y, True, 22, 137)
             for y in ["fatmass", "meanCGM"]]
        self.assertEqual(z[0]["n"], z[1]["n"])
        self.assertEqual(z[0]["a"], z[1]["a"])
        change = tracking(sub, "fiber", 44, 137)
        self.assertEqual(change["n"], len(sub))
        self.assertAlmostEqual(change["diff"], change["dv"]["a"]-change["du"]["a"])

    def test_all_draws_and_columns(self):
        t, a, later = example()
        _, q, v, g, _ = design(t, "fiber", "m", ["fatmass"], device=True)
        rng = np.random.default_rng(25)
        m = rng.normal(size=(len(t), 5))
        m[:, 0] = v[:, 1]
        m = m+m[:, :1]
        z = boot_matrix(q, v[:, 0], m, v[:, 2], g, 201, 9)
        for j, col in enumerate(m.T):
            u = bootstrap(q, np.column_stack([v[:, 0], col, v[:, 2]]), g, 201, 9)
            for k, key in enumerate(["a", "ab"]):
                np.testing.assert_allclose(z[:, k, j], u[key][:, 0], atol=1.e-9)


if __name__ == "__main__":
    unittest.main()
