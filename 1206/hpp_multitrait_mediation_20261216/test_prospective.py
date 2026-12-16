"""Logical boundaries for two-visit clinical measures and repeated blood tests."""
import unittest

import pandas as pd

from inventory import PID
from phenotypes import AWAY
from prospective import calendar, select


class Prospective(unittest.TestCase):
    def setUp(self):
        self.s = pd.Timestamp("2022-01-01")
        self.d = pd.DataFrame({
            "first": self.s - pd.Timedelta(days=20),
            "last": self.s - pd.Timedelta(days=1),
            "gut_date": self.s}, index=[1, 2, 3])
        self.d.loc[3, "last"] = self.s

    def test_blood(self):
        t = pd.DataFrame({PID: [1]*7+[2, 2, 3, 3],
             "day": self.s+pd.to_timedelta([-35, -21, -21, -19, 89, 90, 98, -20, 1096, -20, 91], unit="D"),
             "a": [11, 12, 13, 14, 15, 16, 17, 1, 2, 3, 4],
             "b": [19, 17, 17, 18, 13, None, 16, 3, 4, 5, 6]})
        pre, post = calendar(t, ["a", "b"], "blood_prior", self.d, "gut")
        self.assertEqual(pre.loc[1].tolist(), [11, 17])
        self.assertEqual(post.loc[1].tolist(), [16, 16])
        self.assertTrue(pre.loc[[2, 3]].isna().all().all())

    def test_unique_date_and_boundary(self):
        t = pd.DataFrame({PID: [1, 1, 1, 2, 2, 3, 3], "research_stage": [
             "00_00_visit", "00_00_visit", AWAY, "00_00_visit", AWAY, "00_00_visit", AWAY],
             "day": self.s+pd.to_timedelta([-20, -23, 100, -20, 1095, -25, 90], unit="D"),
             "a": [11, 11, 13, 14, 15, 16, 17]})
        pre, post = calendar(t, ["a"], "body", self.d, "gut")
        self.assertEqual(pre.a.dropna().to_dict(), {2: 14})
        self.assertEqual(post.a.dropna().to_dict(), {2: 15})

    def test_ranking(self):
        rows = [dict(source="s"+str(i//2), x="x", m="m", field=str(i),
                     baseline={"joint": .0001*i}, stable=3 if i == 0 else 4, concordant=i != 1)
                for i in range(20)]
        self.assertEqual([z["field"] for z in select(rows[::-1])], ["2", "4", "6", "8", "10", "12"])


if __name__ == "__main__":
    unittest.main()
