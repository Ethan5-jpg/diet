"""Synthetic tests for same-row DXA contrasts and prior measurement dates."""
import unittest
import numpy as np
import pandas as pd

import earlier as e
from test_paths import sample
from paths import path


def panel():
    d = sample(500)
    noise = np.random.default_rng(105).normal(size=(3, len(d)))
    d["base_bmi"] = 22+d.y+noise[0]
    d["base_waist"] = 90+2*d.y+noise[1]
    d["fiber"], d["gut_fiber"] = d.x, d.m
    d["last"] = d["first"]+pd.Timedelta(days=7)
    d["gut_date"] = d["last"]+pd.Timedelta(days=2)
    d["base_fatmass"] = 20+d.y
    d["wave2_fatmass"] = 20+1.3*d.y+noise[2]
    d["base_fatmass_date"] = d["first"]-pd.Timedelta(days=4)
    d["wave2_fatmass_date"] = d["gut_date"]+pd.Timedelta(days=500)
    d["base_bmi_date"], d["base_waist_date"] = d["first"], d["first"]
    return d


class Earlier(unittest.TestCase):
    def test_calendar(self):
        d = panel()
        d.loc[0, "base_bmi_date"] += pd.Timedelta(days=1)
        d.loc[1, "base_fatmass_date"] = d.loc[1, "gut_date"]
        d.loc[2, "base_fatmass_date"] = d.loc[2, "first"]
        d.loc[3, "base_fatmass_date"] = d.loc[3, "first"]-pd.Timedelta(days=731)
        d.loc[4, "base_waist"] = np.nan
        d.loc[5, "wave2_fatmass_date"] = d.loc[5, "gut_date"]+pd.Timedelta(days=89)
        z = e.eligible(d)
        self.assertEqual(len(z), len(d)-3)
        self.assertEqual(z.index[~z.start].tolist(), [1, 3])
        self.assertEqual(z.index[z.start & ~z.early].tolist(), [2])

    def test_coefficients_and_bootstrap(self):
        t = e.eligible(panel())
        z = e.estimate(t, [], 98, 239)["results"]
        for key, cols in [("reference", []), ("proxy", e.PROXY), ("scan", ["y0"]),
                          ("combined", [*e.PROXY, "y0"])]:
            p = path(t, e.X, e.M, "y2", extra=cols, draws=239, seed=98)
            self.assertAlmostEqual(z[key]["value"], p["ab"])
            np.testing.assert_allclose(z[key]["ci"], p["ci_ab"])
        self.assertAlmostEqual(z["add"]["value"], -z["via_b"]["value"]-z["via_a"]["value"])
        self.assertEqual([k for k, r in z.items() if "joint" in r], list(e.FOCUS))
        self.assertAlmostEqual(z["via_b"]["value"], z["earlier"]["value"]*z["gamma"]["value"])

    def test_missing_scan_and_threshold(self):
        t = e.eligible(panel().assign(base_fatmass=np.nan))
        self.assertEqual(e.estimate(t.iloc[:198], [], 29, 60, paired=False)["status"], "insufficient")
        r = e.estimate(t, [], 19, 72, paired=False)
        self.assertNotIn("combined", r["results"])
        self.assertEqual(r["families"], 250)
        with self.assertRaisesRegex(ValueError, "eligible prior"):
            e.estimate(t, [], 19, 72, paired=True)

    def test_stale_reference(self):
        t = e.eligible(panel())
        row = path(t, e.X, e.M, "y2")
        second = path(t, e.X, e.M, "y2", extra=e.PROXY)
        e.check_prior(t, [], dict(sameBody=row, body=second))
        with self.assertRaisesRegex(ValueError, "previous analysis"):
            e.check_prior(t, [], dict(sameBody=row, body=row))

    def test_tail_budget(self):
        x = np.arange(10002)/100.
        q = e.summarize(x, True)
        np.testing.assert_allclose(q["joint"], np.quantile(x[1:], [.025/9., 1.-.025/9.]))
