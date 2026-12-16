"""Compare orthonormal differences with a regression on explicit family indicators."""
import unittest

import numpy as np
import pandas as pd

from families import family_fit, within
from inventory import FAM
from paths import clipped, zscore
from scores import confounders
from test_paths import sample


class Families(unittest.TestCase):
    def test_fe_equivalence(self):
        d = sample(430)
        # Include singletons, pairs and larger families.
        d[FAM] = np.repeat(np.arange(160), [1]*20+[2]*50+[3]*50+[4]*40)
        r = family_fit(d, "x", "m", "y", [], 201, 775)
        t = d.loc[d[FAM].duplicated(keep=False)]
        self.assertEqual(r["families"], 140)
        self.assertEqual(r["n"], 410)
        x, m, y = zscore(clipped(t[["x", "m", "y"]].to_numpy(float))).T
        c = np.column_stack([confounders(t, np.ones(len(t), dtype=bool)), pd.get_dummies(t[FAM]), x])
        a = np.linalg.lstsq(c, m, rcond=1.e-10)[0][-1]
        b = np.linalg.lstsq(np.column_stack([c, m]), y, rcond=1.e-10)[0][-1]
        self.assertAlmostEqual(a, r["conditional"]["a"], places=10)
        self.assertAlmostEqual(b, r["conditional"]["b"], places=10)
        self.assertAlmostEqual(a*b, r["conditional"]["ab"], places=10)

    def test_demeaned_sum_of_squares(self):
        mat = np.random.default_rng(8).normal(size=(45, 5))
        g = np.repeat(np.arange(15), 3)
        v, ids = within(mat, g)
        self.assertEqual(len(ids), 30)
        e = mat-pd.DataFrame(mat).groupby(g).transform("mean").to_numpy()
        np.testing.assert_allclose(v.T@v, e.T@e)


if __name__ == "__main__":
    unittest.main()
