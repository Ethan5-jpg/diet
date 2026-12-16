"""Check the matched-training design using fabricated profiles and phenotypes."""
import unittest

import numpy as np

from longitudinal import SHIFT, term
from paths import path
from scores import clr, confounders, train_score
from test_paths import sample
from transfer import METHODS, estimate, learn


class Transfer(unittest.TestCase):
    def test_ridge_convention_and_blinding(self):
        s = sample(520)
        rng = np.random.default_rng(901)
        s["role"], s["r_ordered"] = "discovery", True
        for col in ["d_x", *SHIFT]:
            s[col] = rng.normal(size=len(s))
        a = rng.dirichlet(np.ones(40), size=len(s))
        b = rng.dirichlet(np.ones(40), size=len(s))
        sel, u, v = learn(s, a, b, "x")
        p = train_score(a, s.x.to_numpy(), confounders(s, np.ones(len(s), bool)))
        np.testing.assert_array_equal(p["sel"], sel)
        np.testing.assert_allclose(p["coef"], u, atol=1.e-10)
        self.assertAlmostEqual(v.sum(), 0., places=12)
        s["y"] *= 88
        s["x"] *= -1.
        _, a2, b2 = learn(s, a, b, "x")
        np.testing.assert_allclose(v, b2, atol=1.e-10)
        np.testing.assert_allclose(-u, a2, atol=1.e-10)
        np.testing.assert_allclose(clr(a, sel) @ v, np.log(a+1.e-6) @ v, atol=1.e-12)
        s.loc[3, "role"] = "outside"
        with self.assertRaisesRegex(ValueError, "training data"):
            learn(s, a, b, "x")

    def test_compare_identical_and_replay(self):
        d = sample(600)
        d["d_x"] = d.x
        for k in METHODS:
            d["x_"+k] = d["x_"+k+"_delta"] = d.m
        r = estimate(d, "x", "y", [], 99, 119)
        b = path(d, "x", "m", "y", seed=99, draws=119)
        np.testing.assert_allclose(r["change"]["ci"], b["ci_ab"], atol=1.e-10)
        np.testing.assert_allclose(r["vs_baseline"]["ci"], 0., atol=1.e-10)
        u = estimate(d, "x", "delta", [], 99, 119)
        t = term(d, "x", "m", [], 119, 99)
        np.testing.assert_allclose(u["change"]["ci"], t["ci"], atol=1.e-10)
        self.assertAlmostEqual(u["change"]["p"], t["p"])
        self.assertNotIn("change", estimate(d.head(110), "x", "y", [], 99, 119))


if __name__ == "__main__":
    unittest.main()
