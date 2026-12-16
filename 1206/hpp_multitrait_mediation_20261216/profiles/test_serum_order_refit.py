import unittest
import serum_order_refit as r
import numpy as np


class OrderRefitTests(unittest.TestCase):
    def test_agreement(self):
        rng=np.random.default_rng(747)
        v=rng.normal(size=(130,6))
        c=np.column_stack([np.ones(len(v)),rng.normal(size=(len(v),3))])
        w=r.scenarios({"base":c},v)
        for j,k in [(0,"plant"),(1,"full")]:
            base=r.b.effects(c,v[:,[j,3,4,5]])
            for label,ref in [("follow","follow"),("change","change"),("prior","prior"),
                              ("stool_alone","conditioned"),("stool_combined","outcome_adjusted")]:
                self.assertAlmostEqual(w["base."+k+"."+label],base[ref])
        u=r.scenarios({"base":c},v[:,[0,2,1,3,4,5]])
        self.assertAlmostEqual(w["base.shared.follow"],-u["base.shared.follow"])
        self.assertAlmostEqual(w["base.upf_given_fiber.follow"],u["base.fiber_given_upf.follow"])

    def test_calibration(self):
        rng=np.random.default_rng(103)
        x=rng.normal(size=(290,16))
        z=rng.normal(size=(83,16))
        y=rng.normal(size=(len(x),2))
        y[:20,1]=np.nan
        rows=np.arange(205)
        a=r.calibrated((x,y,z),rows)
        y[220:]=1000.
        b=r.calibrated((x,y,z),rows)
        np.testing.assert_allclose(a,b)
        y[0:10,0]=2000.
        d=r.calibrated((x,y,z),rows)
        np.testing.assert_allclose(a[:,1],d[:,1])
        self.assertFalse(np.allclose(a[:,0],d[:,0]))
