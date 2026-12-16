"""Coverage geometry, sign symmetry, common-sample tests and paired-fit parity."""
import unittest
import numpy as np
import ranks as h
from test_paths import sample
from paths import path


class Panel(unittest.TestCase):
    def test_projection(self):
        rng = np.random.default_rng(7203)
        for _ in range(40):
            a, b = np.sort(rng.normal(size=(2, 2)), axis=1)
            u = np.linspace(*a, 90)
            v = np.linspace(*b, 90)
            g = (abs(v[:, None]+u)-abs(v[:, None]-u))/2
            l, r = h.gap_bounds(a, b)
            self.assertTrue(l <= g.min()+1.e-12 and g.max() <= r+1.e-12)
            np.testing.assert_allclose([l, r], [g.min(), g.max()], atol=1.e-12)
        self.assertEqual(h.gap_bounds([-2, 1], [0, 3]), [-2, 1])

    def test_order(self):
        z = np.zeros((4, 4), bool)
        z[1, 3] = z[0, 1] = True
        m, ranks = h.closure(z)
        self.assertTrue(m[0, 3] and not z[0, 3])
        self.assertEqual(ranks.tolist(), [[1, 2], [2, 3], [1, 4], [3, 4]])
        z[3, 0] = True
        with self.assertRaisesRegex(ValueError, "cycle"):
            h.closure(z)

    def test_signed_and_tied(self):
        x = np.zeros((1100, 2, 4))
        x[:] = [-.1, .4, 0., -.4]
        x[1:] += np.random.default_rng(8832).normal(size=x[1:].shape)*.002
        c, t = h.inference(x)
        self.assertEqual(t[0]["ranks"], [[3, 3], [1, 2], [4, 4], [1, 2]])
        u, v = h.inference(x*np.array([1, -1, 1, 1]))
        self.assertAlmostEqual(c, u)
        self.assertEqual([z["ranks"] for z in t], [z["ranks"] for z in v])
        for a, b in zip(t[1]["contrasts"], v[1]["contrasts"]):
            np.testing.assert_allclose(a["projected"], b["projected"])

    def test_degenerate(self):
        with self.assertRaisesRegex(ValueError, "degenerate"):
            h.inference(np.zeros((201, 1, 2)))

    def test_sample_and_individual_regression(self):
        d = sample(550)
        d["fiber"], d["gut_fiber"] = d.x, d.m
        rng = np.random.default_rng(205)
        for k in [*h.BEHAV, *h.MED, *h.ENRICH, *h.PANEL, "height"]:
            d[k] = rng.uniform(1, 10, len(d))
        d["fatmass"] = 20+d.y
        d.loc[0, "sos"] = np.nan
        d.loc[1, "upf"] = np.nan
        d.loc[2, "height"] = 0.
        t = h.common(d)
        self.assertEqual(len(t), len(d)-3)
        self.assertEqual(h.analyze(t.iloc[:40], 702)["status"], "insufficient")
        r = h.analyze(d, 702, 141)
        self.assertEqual(r["tests"], 112)
        for key, extra in [("primary", []), ("expanded", h.ENRICH)]:
            p = path(t, "x", "m", "fatmass", draws=141, seed=702, device=True, extra=extra,
                     c_more=t[h.BEHAV+h.MED].to_numpy() if extra else None)
            z = r["models"][key]
            self.assertAlmostEqual(z["ab"][6], p["ab"])
            np.testing.assert_allclose(z["pointwise"][6], p["ci_ab"], atol=1.e-10)
