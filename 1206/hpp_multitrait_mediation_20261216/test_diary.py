"""Algebra and deterministic recovery tests under independent replicate error."""
import unittest

import numpy as np
import pandas as pd

from diary import block_fit, estimate, splits
from inventory import PID


class Diary(unittest.TestCase):
    def test_no_error(self):
        r = np.random.default_rng(8)
        a, b, m, y = r.normal(size=(4, 500))
        z = estimate(np.ones((500, 1)), a, a, m, y, np.arange(500)//2, draws=201, seed=123)
        self.assertAlmostEqual(z["naive"], z["corrected"])
        self.assertAlmostEqual(z["reliability"], 1.)

    def test_exact_moments(self):
        # R has independent columns T, e1, e2, noise M and noise Y, unit variance.
        # A=T+e1, B=T+e2, M=.6T+u, Y=.8T+.3M+v.
        mat = np.array([[1., .5, .5, 0., 0.], [0., .5, -.5, 0., 0.],
                        [.6, 0., 0., 1., 0.], [.98, 0., 0., .3, 1.]])
        gram = np.eye(5)
        gram[1:, 1:] = mat@mat.T
        z = block_fit(gram[None, :, :], 1)[0]
        self.assertAlmostEqual(z[0], 2./3.)
        self.assertAlmostEqual(z[2], .6*.3*np.sqrt(1.5/(.98**2+.3**2+1.)))
        expected_naive = (.6/1.5) * ((.888-.6*.98/1.5)/(1.36-.6**2/1.5))
        self.assertAlmostEqual(z[1], expected_naive*np.sqrt(1.5/(.98**2+.3**2+1.)))
        mat[3] = [.8, 0., 0., 0., 1.]
        gram[1:, 1:] = mat@mat.T
        null = block_fit(gram[None, :, :], 1)[0]
        self.assertGreater(null[1], 0.)
        self.assertAlmostEqual(null[2], 0.)

    def test_balanced_odd(self):
        d = pd.DataFrame({PID: np.repeat([0, 1, 2], [7, 6, 5]), "date": range(18),
                          "density": np.arange(18.), "UPF_lower_pp": np.arange(18.)})
        h = splits(d, "chronological")
        self.assertEqual(h.index.tolist(), [0, 1])
        self.assertEqual(h.loc[0].fiber_A, 1.)
        self.assertEqual(h.loc[0].fiber_B, 5.)
        a = splits(d, "alternating")
        self.assertEqual(a.loc[0].fiber_A, 2.)
        self.assertEqual(a.loc[0].fiber_B, 3.)


if __name__ == "__main__":
    unittest.main()
