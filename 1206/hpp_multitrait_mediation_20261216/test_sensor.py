import unittest

import numpy as np
import pandas as pd

from inventory import PID
from paths import design, paired
from sensor import G, fit, halves
from test_paths import sample


class Sensor(unittest.TestCase):
    def test_split_day_alignment(self):
        d = pd.DataFrame({PID: np.repeat([100, 200, 300], [7, 6, 5]), "date": pd.date_range("2020-01-01", periods=18),
                          G: np.arange(18.)})
        q = halves(d.iloc[::-1])
        self.assertEqual(q.loc[100, "glucose_early"], 1.)
        self.assertEqual(q.loc[100, "glucose_late"], 5.)
        self.assertEqual(q.loc[200, "glucose_equal"], 9.5)
        self.assertTrue(np.isnan(q.loc[300, "glucose_late"]))
        with self.assertRaises(ValueError):
            halves(pd.concat([d, d.iloc[:1]]))

    def test_equal_original_and_residual_units(self):
        d = sample(612)
        d["fiber"], d["gut_fiber"], d["fatmass"] = d.x, d.m, d.y
        z = fit(d, "meanCGM", [], False, 191, 55)
        reference = paired(d, "x", "m", "y", draws=191, seed=55)
        self.assertAlmostEqual(z["marginal"]["gap"], reference["gap"])
        np.testing.assert_allclose(z["marginal"]["ci"], reference["gap_ci"], atol=1.e-9)
        _, q, v, _, _ = design(d, "x", "m", ["y", "meanCGM"], device=True)
        r = v - q @ (q.T@v)
        beta = np.linalg.lstsq(r[:, :2], r[:, 2:], rcond=None)[0][1]
        a = r[:, 0]@r[:, 1]/(r[:, 0]@r[:, 0])
        expected = a*beta/r[:, 2:].std(0, ddof=1)
        np.testing.assert_allclose([z["residual"]["fat"], z["residual"]["glucose"]], expected)
        self.assertGreater(fit(d, "meanCGM", [], True, 21, 51)["rank"], z["rank"])


if __name__ == "__main__":
    unittest.main()
