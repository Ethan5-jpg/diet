import unittest
import fiber_brackets as b
from inventory import FAM
import numpy as np
import pandas as pd


class Brackets(unittest.TestCase):
    def test_signs_and_equality(self):
        rng=np.random.default_rng(827)
        u=rng.normal(size=(500,3))*.0001
        for i in (-1,1):
            for j in (-1,1):
                v=np.array([.06*i,.12*j])
                r=b.gap(v,u,1,0)
                self.assertGreater(r["bounds"][0],0)
                self.assertLess(r["p"],.001)
                self.assertEqual(b.gap(v,u,0,1)["p"],1.)
                self.assertAlmostEqual(b.gap([i,j],u,1,0)["p"],1.)

    def test_common_degree(self):
        rng=np.random.default_rng(117)
        n=521
        m=rng.normal(size=n)
        c=np.ones((n,1))
        v=[rng.normal(size=(n,j)) for j in (3,15,33)]
        co,info=b.directions(v,c,m)
        for beta,r,x in zip(co,info,v):
            raw=b.s.ridge_direction(x,m,c)
            self.assertTrue(np.allclose(beta[:,1],raw))
            self.assertGreaterEqual(r["lam"],1.)
            self.assertEqual(r["target"],min(a["df"] for a in info))

    def test_same_people_and_both_gaps(self):
        rng=np.random.default_rng(2304)
        n=3000
        t=pd.DataFrame({FAM:np.arange(n)//2})
        x=rng.normal(size=n)
        m=.7*x+rng.normal(size=n)
        y=m[:,None]*[0,-.4,1.2]+rng.normal(size=(n,3))
        v=b.evaluate(t,x,m,y,np.ones((n,1)))
        self.assertTrue(v["inside"])
        self.assertLess(v["p"],.001)
        w=b.evaluate(t,x,m,y[:,[1,0,2]],np.ones((n,1)))
        self.assertFalse(w["inside"])
        self.assertGreater(w["p"],.5)
        self.assertIsNone(b.combined({}))
        both=b.combined(dict(zip(b.s.EVAL,[v,w])))
        self.assertEqual(both["rank"],1.)
        self.assertFalse(both["intermediate"])

    def test_incomplete(self):
        rows={"x":{},"b":{"samples":{"matched":{"both":None,"pooled":{"ab":[.01,.1,.2],"joint":.001,"p":.4}}}}}
        b.adjust(rows)
        v=rows["b"]["samples"]["matched"]["pooled"]
        self.assertAlmostEqual(v["path_holm"],.008)
        self.assertEqual(v["rank_holm"],1.)
