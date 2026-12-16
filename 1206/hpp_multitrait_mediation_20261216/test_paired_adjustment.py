import unittest

import numpy as np

from layers import BEHAV, MED
from paired_adjustment import CGM, ENRICH, SIZE, Y, common, contrast, simulate
from paths import paired
from test_paths import sample


class PairedAdjustment(unittest.TestCase):
    def test_mask_and_main_pair(self):
        d = sample(650)
        d["fiber"], d["gut_fiber"] = d.x, d.m
        rng = np.random.default_rng(205)
        for k in [*BEHAV, *MED, *ENRICH, *SIZE, *CGM[1:], "height", "weight", "lean"]:
            d[k] = rng.uniform(1, 10, len(d))
        d["fatmass"] = d["base_fatmass"] = 20+d.y
        d["base_fatmass_date"] = d["base_lean_date"] = d["first"]
        d.loc[0, "base_fatmass"] = 1000.
        d.loc[1, "waist"] = np.nan
        d.loc[2, "base_fatmass_date"] = d["first"].iloc[0]
        t = common(d)
        self.assertEqual(len(t), len(d)-3)
        cube, est = simulate(t, [], 91, 30)
        pairs, critical = contrast(cube)
        expected = paired(t, "x", "m", "fatmass", draws=91, seed=30)
        self.assertAlmostEqual(est["main_fatmass"]["ab"], expected["target"])
        z = pairs["main_fatmass_meanCGM"]
        np.testing.assert_allclose(z["ci"], expected["gap_ci"])
        self.assertAlmostEqual(z["gap"], expected["gap"])
        self.assertGreater(critical, 1.)
        self.assertEqual(len(pairs), 24)

    def test_orientations(self):
        cube = np.zeros((1500, 3, len(Y)))
        cube[:, :, :2] = [-.1, .1]
        cube[:, :, 2] = -.3
        cube[1:] += np.random.default_rng(31).normal(size=cube[1:].shape)*.002
        pairs, _ = contrast(cube)
        for label, p in pairs.items():
            self.assertEqual(p["larger"], not label.endswith("meanCGM"))


if __name__ == "__main__":
    unittest.main()
