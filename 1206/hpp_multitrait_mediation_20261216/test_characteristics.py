"""Eligibility flow and units from synthetic repeated visits."""
import unittest

import numpy as np

from characteristics import COLUMNS, describe, table
from inventory import PID, ROLE
from phenotypes import ROLE_NAME
from test_later_score import dated


class Summary(unittest.TestCase):
    def test_flow_and_units(self):
        t = dated().assign(role="reserved", span=20, r_ordered=True)
        t[PID] = np.arange(len(t))
        t[ROLE] = ROLE_NAME["reserved"]
        for v in COLUMNS+["oral_fiber"]:
            if v not in t:
                t[v] = t.x
        t["fatmass"] = 15000.
        t.loc[t.index[200:], "fatmass"] = np.nan
        z = table(t, t, "reserved")
        self.assertEqual(z["flow"]["paired"], 200)
        self.assertEqual(z["summaries"]["paired"]["columns"]["fat_kg"]["mean"], 15)
        self.assertNotIn("fat_kg", z["balance"])
        self.assertEqual(z["summaries"]["eligible"]["female"], t.sex_code.eq(0).sum())
        self.assertIn("status", describe(t.iloc[:34]))
        t.loc[0, "days"] = 2
        with self.assertRaisesRegex(ValueError, "diary flow"):
            table(t, t, "reserved")


if __name__ == "__main__":
    unittest.main()
