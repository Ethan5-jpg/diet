import unittest

import numpy as np
import pandas as pd

from lipid_family import GROUPS, MAIN, PRIOR, Y, correct, evaluate, profiles
from paths import path
from test_paths import sample


class LipidFamily(unittest.TestCase):
    def test_measurement_support(self):
        names = [str(i)+":"+str(k) for i in [44, 47, 50, 55, 58] for k in [1, 2, 6, 7]] + ["49:2", "51:1"]
        a = pd.DataFrame(np.random.default_rng(1).lognormal(size=(480, len(names))), columns=names)
        train = a.index < 300
        tr = pd.Series(train, index=a.index)
        a.iloc[:120, 0] = np.nan
        first, c = profiles(a, tr)
        self.assertNotIn(names[0], c["otherTAG"])
        self.assertFalse(set(c["otherTAG"]) & PRIOR)
        a.loc[~tr, "49:2"] *= 3.
        a.loc[~tr, names[0]] = 15.
        b, c2 = profiles(a, tr)
        np.testing.assert_allclose(b[GROUPS], first[GROUPS])
        self.assertEqual(c, c2)
        for k in [False, True]:
            u, _ = profiles(a, tr, ranked=k)
            a.loc[~tr] *= 2.
            v, _ = profiles(a, tr, ranked=k)
            np.testing.assert_allclose(u.loc[tr], v.loc[tr])
        a.loc[401, c["lowerTAG"]] = 0.
        q, _ = profiles(a, tr)
        self.assertTrue(np.isnan(q.loc[401, "difference"]))

    def test_conditional_path_and_family(self):
        t = sample(500)
        for j, k in enumerate(MAIN):
            t[k] = t.y + np.random.default_rng(45+j).normal(size=len(t))
        a = evaluate(t, "x", "m", False, 51, 801)
        r = path(t, "x", "m", "ln492", extra=["otherTAG"])
        self.assertAlmostEqual(a["given_others"]["ab"], r["ab"])
        self.assertEqual(list(a), Y)
        z = {role: {str(i): dict(a=1., b=1., joint=.0005) for i in range(56)}
             for role in ["reserved", "outside"]}
        z["outside"]["0"]["a"] = -1.
        h = correct(z, 56)
        self.assertEqual(h["0"], 1.)
        self.assertAlmostEqual(h["1"], .028)
        z["outside"] = {}
        self.assertEqual(min(correct(z, 56).values()), 1.)


if __name__ == "__main__":
    unittest.main()
