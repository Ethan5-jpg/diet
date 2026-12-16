import unittest

import numpy as np
import pandas as pd

from attrition import composition, fitted_prob, samples
from inventory import FAM
from layers import BEHAV, MED
from paths import bootstrap, design, path
from test_paths import sample


class Attrition(unittest.TestCase):
    def test_unit_weights(self):
        t = sample(800)
        d, q, v, g, _ = design(t, "x", "m", ["y", "meanCGM"])
        got = samples(q, v, g, np.ones(len(d)), 151, 51)
        self.assertAlmostEqual(got[0, 0], path(t, "x", "m", "y")["ab"])
        np.testing.assert_allclose(got[1:], bootstrap(q, v, g, 151, 51)["ab"], atol=1.e-9)
        w = np.linspace(1, 2, len(d))
        z = samples(q, v, g, w, 12, 806)
        root = np.sqrt(w)[:, None]
        def fit(l, r):
            return np.linalg.lstsq(root*l, root[:, 0]*r, rcond=None)[0][-1]
        sd = np.sqrt(np.average((v-np.average(v, 0, weights=w))**2, 0, weights=w))
        prod = fit(np.column_stack([q, v[:, 0]]), v[:, 1])*fit(np.column_stack([q, v[:, :2]]), v[:, 2])
        self.assertAlmostEqual(prod*sd[0]/sd[2], z[0, 0])

    def test_future_value_absent_from_probability(self):
        d = sample(800)
        rng = np.random.default_rng(303)
        for k in [*BEHAV, *MED, "events", "gut_lag", "y0", "y2"]:
            d[k] = rng.normal(size=len(d))
        d["level"] = d.y0 + rng.normal(size=len(d)) > 0
        p = fitted_prob(d, "x", "m", [], d[FAM].to_numpy(), 1)
        d["y2"] *= 18
        p2 = fitted_prob(d, "x", "m", [], d[FAM].to_numpy(), 1)
        np.testing.assert_allclose(p, p2)
        self.assertGreater(p[d.level].mean(), p[~d.level].mean())

    def test_date_agreement(self):
        d = pd.DataFrame()
        for k in ["base_", "wave2_"]:
            d[k+"fatmass"] = [23000., 23000., 23000.]
            d[k+"lean"] = [56000., 0., 56000.]
            d[k+"fatmass_date"] = pd.Timestamp("2022-02-12")
            d[k+"lean_date"] = pd.to_datetime(["2022-02-12","2022-02-12","2022-02-13"])
        z = composition(d)
        self.assertEqual(z.wave2_ratio.notna().tolist(), [True, False, False])


if __name__ == "__main__":
    unittest.main()
