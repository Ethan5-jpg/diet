import unittest

import numpy as np

from paths import paired
from residual_check import bound, diagnostic, sensitivity
from test_later_score import dated


class ResidualTests(unittest.TestCase):
    def test_orthogonal_components(self):
        q, _ = np.linalg.qr(np.column_stack([np.ones(180), np.random.default_rng(6).normal(size=(180, 4))]))
        c, x, m, e, f = q.T
        # Standardized X and M with a known first path and residual error correlation.
        m_obs = .6*x+.8*m
        y = -.3*m_obs+.2*x+.5*(.2*m+np.sqrt(.96)*e)
        g = .1*m_obs-.1*x+f
        v = np.column_stack([c, x, m_obs, y, g])
        s = sensitivity((v.T@v)[None, :, :], 1)[0]
        adjusted = s[0]-s[4]*.2/np.sqrt(.96)
        self.assertAlmostEqual(adjusted, -.18/np.linalg.norm(y))
        self.assertGreater(s[7], 0.)
        self.assertAlmostEqual(bound(s[None, :2], s[None, 4:6], s[7])[0], 0.)
        v = v[:, [0, 1, 2, 4, 3]]
        self.assertEqual(sensitivity((v.T@v)[None, :, :], 1)[0, 7], 0.)

    def test_matches_paired_projection(self):
        d = dated().assign(fatmass=lambda t: t.y)
        r = diagnostic(d, [], 541, 35)["estimates"]
        p = paired(d, "fiber", "gut_fiber", "fatmass", draws=35, seed=541)
        self.assertAlmostEqual(r["gap"]["value"], p["gap"])
        np.testing.assert_allclose(r["gap"]["range"], p["gap_ci"])


if __name__ == "__main__":
    unittest.main()
