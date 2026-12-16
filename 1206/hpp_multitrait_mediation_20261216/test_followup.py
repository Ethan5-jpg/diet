"""Synthetic independence, chronology and scale checks for secondary analyses."""
import unittest

import numpy as np
import pandas as pd

from inventory import FAM
from longitudinal import correct, ordered_frame, term
from paths import path
from prediction import gains, predictions
from test_paths import sample


class Followup(unittest.TestCase):
    def test_term_matches_first_path(self):
        d = sample()
        a = term(d, "x", "m", [], 109, 19)
        b = path(d, "x", "m", "y", draws=109, seed=19)
        for k, v in [("beta", "a"), ("p", "pa"), ("ci", "ci_a")]:
            np.testing.assert_allclose(a[k], b[v], atol=1.e-10)

    def test_dates_boundaries(self):
        day = pd.Timestamp("2020-01-20")
        d = pd.DataFrame(dict(
            first=day-pd.Timedelta(days=11), last=day-pd.Timedelta(days=1), gut_date=day,
            base_q=[1.]*6, wave2_q=[2.]*6,
            base_q_date=day+pd.to_timedelta([-11, -12, -5, -11, -4, -5], unit="D"),
            wave2_q_date=day+pd.to_timedelta([90, 1095, 89, 1096, 91, 92], unit="D")))
        d["base_q_end"] = d.base_q_date
        d.loc[4, "base_q_end"] = day
        d.loc[5, "last"] = day
        z = ordered_frame(d, "q")
        self.assertEqual(z.index[z.level].tolist(), [0, 1, 4])
        self.assertEqual(z.index[z.level & z.start].tolist(), [0, 1])
        self.assertEqual(z.index[z.level & z.early].tolist(), [1])

    def test_missing_prespecified_test(self):
        f = {"r": {"a": {"p": .02}}, "s": {"a": {}}, "k": {"a": {"p": .04}}}
        correct(f)
        self.assertAlmostEqual(f["r"]["a"]["holm"], .06)
        self.assertAlmostEqual(f["k"]["a"]["holm"], .08)

    def test_no_test_y_fit_and_r2_convention(self):
        d = sample(1400)
        d["role"] = np.where(d[FAM] % 3 == 0, "reserved", "discovery")
        a = predictions(d, "y", "x", "m", "reserved")
        d.loc[d.role.eq("reserved"), "y"] *= -4.
        b = predictions(d, "y", "x", "m", "reserved")
        np.testing.assert_allclose(a[2], b[2])
        r = gains(a, seed=191, draws=103)
        y, pred = a[1], a[2]
        independent = 100.*(1.-((y[:, None]-pred)**2).mean(0)/y.var())
        np.testing.assert_allclose(r["r2"], independent)
        self.assertAlmostEqual(r["score"]["gain"], independent[1]-independent[0])
        self.assertAlmostEqual(r["interaction"]["gain"], independent[2]-independent[1])
        self.assertEqual(r["families"], len(y)//2)


if __name__ == "__main__":
    unittest.main()
