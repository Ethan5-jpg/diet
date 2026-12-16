import unittest

import numpy as np

from body_score import BODY, XS, augment, fit, project
from inventory import FAM
from paths import clipped, path, zscore
from scores import confounders, residual
from test_paths import sample


def setup():
    rng = np.random.default_rng(121)
    d = sample(820)
    d["role"] = np.where(d.cv_fold.isna(), "reserved", "discovery")
    d["bmi"], d["height"], d["waist"] = d.m, d.y, d.x+.15*d.y
    d["fiber"], d["upf"] = d.x, rng.normal(size=len(d))
    d["fatmass"] = d["base_fatmass"] = 25+d.y
    d["lean"] = 60+d.m
    d["base_fatmass_date"] = d["base_lean_date"] = d["first"]
    ab = rng.lognormal(size=(len(d), 30))
    ab[:, 2] *= np.exp(d.x)
    ab /= ab.sum(1, keepdims=True)
    return d, ab


class BodyScore(unittest.TestCase):
    def test_diet_projection_constraint(self):
        d, a = setup()
        tr = d.role.eq("discovery")
        z = project(d.loc[tr], a[tr], a[tr], "fiber")
        b = zscore(clipped(d.loc[tr, BODY].to_numpy(float)))
        r = residual(confounders(d.loc[tr], np.ones(tr.sum(), bool)), b)
        self.assertLess(np.abs(r.T@z[:, 2]).max(), 1.e-7)
        self.assertGreater(np.abs(r.T@z[:, 0]).max(), 1.)

    def test_blind_to_held_labels(self):
        d, a = setup()
        te = d.role.eq("reserved")
        out, n = augment(d, a)
        self.assertEqual(n, (~te).sum())
        z, h = fit(out, "fiber", "meanCGM", 731, 101)
        for k in z:
            ref = path(out, "fiber", "fiber_"+k, "meanCGM", device=True)
            self.assertAlmostEqual(z[k]["ab"], ref["ab"])
        self.assertAlmostEqual(h["value"], z["constrained"]["ab"]-z["same"]["ab"])
        d.loc[te, BODY+XS+["meanCGM", "fatmass"]] += 20.
        changed, _ = augment(d, a)
        cols = ["fiber_"+k for k in z]
        np.testing.assert_allclose(out[cols], changed[cols])
        d.loc[te, FAM] = d.loc[~te, FAM].iloc[0]
        with self.assertRaises(ValueError):
            augment(d, a)


if __name__ == "__main__":
    unittest.main()
