import unittest

import numpy as np
import pandas as pd

from calendar_support import analyse, calibrate, supported
from layers import BEHAV, MED
from paths import path
from test_paths import sample


class CalendarSupport(unittest.TestCase):
    def test_quarters_and_calibration(self):
        dates = pd.to_datetime(["2020-01-01", "2020-04-14", "2020-09-20", "2021-01-10"])
        s = [(45, 10), (99, 70), (30, 9), (110, 10)]
        t = pd.DataFrame(dict(first=np.repeat(dates, [z[0] for z in s]),
                              level=np.concatenate([np.arange(n) < k for n, k in s])))
        t.index = np.arange(3000, 3000+len(t))[::-1]
        q = t.loc[supported(t)]
        self.assertEqual(len(q), 144)
        w = calibrate(q, np.arange(1, 81, dtype=float))
        self.assertAlmostEqual(w[:10].sum(), 45.)
        self.assertAlmostEqual(w[10:].sum(), 99.)

    def test_common_sample_and_scale(self):
        d = sample(1250)
        rng = np.random.default_rng(820)
        for name in [*BEHAV, *MED]:
            d[name] = rng.integers(0, 2, len(d)).astype(float)
        d["events"] = rng.integers(5, 20, len(d))
        d["fiber"], d["gut_fiber"], d["base_fatmass"] = d.x, d.m, d.y
        d["gut_lag"] = rng.integers(1, 14, len(d))
        d["base_fatmass_date"] = d["first"]
        d["last"] = d["first"]+pd.Timedelta(7, unit="D")
        d["gut_date"] = d["last"]+pd.to_timedelta(d.gut_lag, unit="D")
        d["wave2_fatmass_date"] = d.gut_date+pd.Timedelta(730, unit="D")
        d["wave2_fatmass"] = d.y+rng.normal(size=len(d))
        d.loc[(rng.random(len(d)) < .45) | (d.index >= 1100), "wave2_fatmass"] = np.nan
        u = d.assign(level=d.wave2_fatmass.notna())
        t = u.loc[supported(u) & u.level]
        got = analyse(d, "fatmass", [], seed=81, draws=17)
        self.assertEqual(got["retained"], len(t))
        self.assertAlmostEqual(got["same"]["adjusted"]["estimate"],
                               path(t, "x", "m", "wave2_fatmass", extra=["y"])["ab"])
        d["wave2_fatmass"] *= 2.
        again = analyse(d, "fatmass", [], seed=81, draws=17)
        self.assertEqual(again["balance"], got["balance"])


if __name__ == "__main__":
    unittest.main()
