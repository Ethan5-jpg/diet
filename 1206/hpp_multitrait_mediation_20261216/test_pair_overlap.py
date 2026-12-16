import unittest

import numpy as np

from pair_overlap import analyse, restrict, strata, weights
from test_later_score import dated


class Overlap(unittest.TestCase):
    def test_support(self):
        t = dated()
        t["fatmass"] = t.y
        t["device"] = "A"
        t.loc[:90, "fatmass"] = np.nan
        d, counts = restrict(t, "quarter")
        self.assertEqual(counts["empty"], 91)
        self.assertEqual(counts["target"], len(t)-91)
        t.loc[t.index % 3 == 1, "fatmass"] = np.nan
        r = analyse(t, "quarter", 11, 3)
        self.assertGreater(r["selected"], 200)
        self.assertLessEqual(r["results"]["direct"]["maximum"], 4.)
        t["days"] = 6
        t.loc[1, "days"], t.loc[2, "days"] = 7, 10
        self.assertEqual(strata(t.iloc[:3], "year_days").nunique(), 3)

    def test_counts(self):
        z = np.arange(12).reshape(6, 2)/6.
        m = np.ones(6)
        obs = np.array([True, True, False, False, True, False])
        cell = np.repeat([0, 1], 3)
        w, _ = weights(m, cell, obs, z)
        np.testing.assert_allclose(w[1], [.25, .25, .5])
        m[4] = 0
        self.assertIsNone(weights(m, cell, obs, z))


if __name__ == "__main__":
    unittest.main()
