"""Synthetic checks for the shared DXA sample and the two-role test."""
import unittest

import numpy as np

from layers import BEHAV, MED
from paths import path
from shape import ADDITIONAL, ROLES, compare, correct, same_people
from test_paths import sample


class Shape(unittest.TestCase):
    def test_identical_rows_and_ratio(self):
        d = sample(440)
        rng = np.random.default_rng(91)
        d["fatmass"] = d["base_fatmass"] = rng.uniform(14000, 36000, len(d))
        d["vat"] = d["base_vat"] = rng.uniform(800, 5000, len(d))
        d["trunk"] = d.fatmass*rng.uniform(.3, .7, len(d))
        d["lean"] = rng.uniform(30000, 65000, len(d))
        d["waist"] = rng.uniform(55, 130, len(d))
        d["weight"] = (d.lean+d.fatmass)/1000 + rng.uniform(2, 4, len(d))
        d["height"] = rng.uniform(140, 196, len(d))
        d["fiber"], d["gut_fiber"] = d.x, d.m
        for k in ["upf", "gut_upf", *ADDITIONAL, *BEHAV, *MED]:
            d[k] = rng.normal(size=len(d))
        d.loc[1, "trunk"] = d.loc[1, "fatmass"]
        d.loc[2, "lean"] = 0.
        d.loc[3, "base_vat"] = 1.
        d.loc[4, "protein"] = np.nan
        t = same_people(d)
        self.assertEqual(len(t), len(d)-4)
        np.testing.assert_allclose(np.exp(t.central), t.trunk/(t.fatmass-t.trunk))
        r, z = compare(t, [], "fiber", "main", 51, 222)
        self.assertEqual(len(r), 7)
        self.assertEqual({q["n"] for q in r.values()}, {len(t)})
        v = path(t, "fiber", "gut_fiber", "visceral", extra=["ln_height", "ln_fatmass"])
        self.assertAlmostEqual(r["visceral"]["ab"], v["ab"])
        self.assertAlmostEqual(z["point"], r["fat"]["ab"]-r["leanMass"]["ab"])

    def test_opposite_signs(self):
        z = {key: {j: dict(joint=.001, a=1., b=2.) for j in range(28)} for key in ROLES}
        z["outside"][1]["b"] *= -1
        p = correct(z)
        self.assertAlmostEqual(p[1], 1.)
        self.assertAlmostEqual(p[0], .028)


if __name__ == "__main__":
    unittest.main()
