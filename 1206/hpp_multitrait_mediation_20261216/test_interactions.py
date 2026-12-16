import unittest

import numpy as np

from interactions import effects, errors, intervals, models
from test_paths import sample


class Interactions(unittest.TestCase):
    def test_reserved_outcome_blind(self):
        d = sample(900)
        train = d.cv_fold.notna()
        d["role"] = np.where(train, "discovery", "reserved")
        rng = np.random.default_rng(5512)
        a = rng.dirichlet(np.ones(24), size=len(d))
        d["panel3"] = a[:, :3].sum(1)
        d["gut_shannon"] = -(a*np.log(a)).sum(1)
        t, y, pred, n = models(d, a, "x", "y")
        d.loc[~train, "y"] *= -2.
        _, y2, pred2, _ = models(d, a, "x", "y")
        self.assertEqual(n, train.sum())
        self.assertEqual(len(t), len(pred))
        self.assertFalse(np.array_equal(y, y2))
        np.testing.assert_allclose(pred, pred2)
        np.testing.assert_allclose(pred[:, 2]-pred[:, 1], 2*(pred[:, 3]-pred[:, 1]))
        np.testing.assert_allclose(pred[:, 4]-pred[:, 1], 2*(pred[:, 5]-pred[:, 1]))
        np.testing.assert_allclose(pred[:, 6], .25*(pred[:, 2]+pred[:, 4])+.5*pred[:, 1])

    def test_joint_family_scores(self):
        rng = np.random.default_rng(72)
        g = np.arange(700)//2
        y = rng.normal(size=len(g))
        pred = rng.normal(size=(len(g), 8))
        z = errors(y, pred, g, int(g.max()+1))
        r, diff = effects(z.sum(0))
        actual = 100*(1-((y[:, None]-pred)**2).mean(0)/y.var())
        np.testing.assert_allclose(r, actual)
        np.testing.assert_allclose(diff[0], actual[1]-actual[0])
        np.testing.assert_allclose(diff[1:], actual[2:]-actual[1])
        u = intervals([z, z], 143, 11)
        np.testing.assert_allclose(u[4][0], u[4][1])
        self.assertTrue((u[4][0] <= diff).all())


if __name__ == "__main__":
    unittest.main()
