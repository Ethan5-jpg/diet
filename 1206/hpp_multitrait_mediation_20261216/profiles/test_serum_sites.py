import unittest
import serum_sites as h
from unittest.mock import patch
import numpy as np
import pandas as pd


class SiteTests(unittest.TestCase):
    def test_weighted_equally(self):
        r=np.random.default_rng(241)
        x,y=r.normal(size=(2,120))
        np.testing.assert_allclose(h.balanced(x,y),h.balanced(30*y,x+23))

    def test_sum_of_paths(self):
        rng=np.random.default_rng(320)
        n=130
        t=pd.DataFrame(rng.normal(size=(n,4)),columns=h.LABELS[:-1])
        t["x_predicted"]=t.gut+rng.normal(size=n)
        t["gut_date"]=pd.Timestamp("2020-09-23")
        t["oral_date"]=t.gut_date+pd.to_timedelta(rng.integers(10,size=n),unit="d")
        t[h.FAM]=np.arange(n)//2
        for k in h.SCORES:
            t[k+"0"]=rng.normal(size=n)
            t[k+"1"]=t.gut+rng.normal(size=n)
        c=np.ones((n,1))
        with patch.object(h.a,"designs",return_value={"basic":c,"combined":c}):
            z=h.effects(t)
        for r in z.values():
            u=r["terms"]
            self.assertAlmostEqual(sum(u[k]["value"] for k in h.LABELS[:-1]),r["total"]-r["direct"])
            self.assertAlmostEqual(u["gap"]["value"],u["gut"]["value"]-u["oral"]["value"])
            self.assertGreaterEqual(u["gut"]["holm"],u["gut"]["p"])
