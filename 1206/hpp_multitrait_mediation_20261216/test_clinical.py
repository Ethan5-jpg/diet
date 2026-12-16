import unittest

import numpy as np

from clinical import clinical_models, compare
from interactions import errors, models
from test_paths import sample


class Clinical(unittest.TestCase):
    def test_background_match_and_blinding(self):
        d = sample(800)
        training = d.cv_fold.notna()
        d["role"] = np.where(training, "discovery", "reserved")
        rng = np.random.default_rng(911)
        x = rng.dirichlet(np.ones(30), size=len(d))
        for k in ["bmi", "waist", "height", "panel3", "gut_shannon"]:
            d[k] = rng.normal(size=len(d))
        _, y, p, _ = models(d, x, "x", "y")
        _, b, q, _ = clinical_models(d, x, "x", "y")
        np.testing.assert_allclose(p[:, :2], q[:, :2], atol=1.e-8)
        np.testing.assert_allclose(y, b)
        d.loc[~training, "y"] += 10.
        _, _, held, _ = clinical_models(d, x, "x", "y")
        np.testing.assert_allclose(held, q, atol=1.e-8)
        r, delta = compare(errors(y, q, np.arange(len(y))//2, len(y)//2).sum(0))
        np.testing.assert_allclose(delta[-1], r[-1]-r[-2])
        np.testing.assert_allclose(delta[1], r[2]-r[0])


if __name__ == "__main__":
    unittest.main()
