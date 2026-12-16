import unittest
import numpy as np
import pandas as pd
import serum_entry as h


class EntryTests(unittest.TestCase):
    def test_relatives(self):
        t=pd.DataFrame({h.FAM:[2,2,3,4,5]},index=list("abcde"))
        d=pd.DataFrame({"fiber":[1.,3.,4.]},index=list("acf"))
        family=pd.Series([2,2,3,4,5,4],index=list("abcdef"))
        u=h.partition(t,d,pd.Series([True,False,True],index=d.index),family)
        self.assertEqual(u["new"].index.tolist(),["c","e"])
        self.assertEqual(u["diary"].index.tolist(),["a"])
        self.assertEqual(u["diary"].recorded.loc["a"],1.)

    def test_gap(self):
        def res(x,z):
            return {"nf":110,"tests":{"plant":{"ab":x,"sab":z}}}
        u=h.compare(res(.3,.04),res(.2,.03))["plant"]
        self.assertAlmostEqual(u["se"],.05)
        self.assertAlmostEqual(u["difference"],.1)
        self.assertLess(u["p"],.05)
        self.assertEqual(h.compare({},res(1.,.1)),{})

    def test_unavailable(self):
        v=pd.DataFrame({h.FAM:np.arange(47),**{k:1. for k in h.c.a.SIZE}})
        z=pd.DataFrame({"later":np.arange(47)})
        ans,n=h.analyze({"new":v,"diary":v},{k:z for k in h.TARGETS})
        self.assertEqual(n,112)
        for r in ans.values():
            self.assertNotIn("tests",r["new"])
