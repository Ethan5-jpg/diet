import unittest
import fiber_preexposure as f
import numpy as np
import pandas as pd


class PreTests(unittest.TestCase):
    def test_tie_is_separate(self):
        first=pd.Series(pd.to_datetime(["2021-02-03"]*3))
        day=first+pd.to_timedelta([-1,0,1],unit="D")
        groups=f.strata(day,first)
        self.assertEqual(groups["before"].tolist(),[True,False,False])
        self.assertEqual(groups["same"].tolist(),[False,True,False])
        self.assertEqual(groups["during_or_later"].tolist(),[False,False,True])

    def test_calibrated_gap(self):
        rng=np.random.default_rng(111)
        n=640
        x=rng.normal(size=n)
        m=x*.5+rng.normal(size=n)
        y=rng.normal(size=(n,4))+m[:,None]*[1.,0.,-.4,0.]
        c=np.column_stack([np.ones(n),rng.normal(size=n)])
        h,rows=f.fit(c,x,m,y,np.arange(n)//2,n//2)
        self.assertLess(rows["gaps"]["serum_vs_cgm"]["p"],.01)
        for k,r in rows["tests"].items():
            self.assertAlmostEqual(r["ab"]+r["direct"],r["total"])
