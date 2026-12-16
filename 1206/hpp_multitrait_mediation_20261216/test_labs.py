import unittest

import numpy as np
import pandas as pd

from inventory import PID
from labs import aggregate, family, STAGES


class Labs(unittest.TestCase):
    def test_windows_and_equal_dates(self):
        day = pd.Timestamp("2022-03-01")
        d = pd.DataFrame(dict(first=[day], gut_date=[day+pd.Timedelta(days=10)]), index=[1])
        offsets = [-731, -730, -1, 0, 99, 100, 1105, 1106]
        t = pd.DataFrame({PID: 1, "date": day+pd.to_timedelta(offsets, unit="D"),
                          "tg": [100, 4, 16, 71, 37, 3, 12, 720]})
        z = aggregate(d, t.sample(frac=1., random_state=20), "tg").iloc[0]
        self.assertAlmostEqual(z.pre, np.log(8))
        self.assertAlmostEqual(z.post, np.log(6))
        self.assertAlmostEqual(z.pre_nearest, np.log(16))
        self.assertAlmostEqual(z.post_nearest, np.log(3))
        self.assertEqual((z.pre_count, z.post_count), (2, 2))
        self.assertAlmostEqual(z["diff"], np.log(6/8))

    def test_denominator_with_absent_tests(self):
        rows = {j: {} for j in range(12)}
        rows[2] = {k: {"joint": .0001} for k in STAGES}
        family(rows)
        self.assertAlmostEqual(rows[2]["change"]["holm"], .0072)
        self.assertAlmostEqual(rows[2]["change"]["stage_holm"], .0012)


if __name__ == "__main__":
    unittest.main()
