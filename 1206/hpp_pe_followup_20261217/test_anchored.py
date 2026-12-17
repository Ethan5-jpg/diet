import unittest
import pe_anchored as a
import numpy as np


class Anchored(unittest.TestCase):
    def test_calibration_sign_and_independence(self):
        rng=np.random.default_rng(498452)
        def group(n):
            x=rng.normal(size=(n,9))
            x[3::19,3]=np.nan
            d=np.arange(n)%2
            v=5+x[:,0:1]+rng.normal(size=(n,len(a.KEYS)))*.5
            return dict(x=x,y=v,d=d,g=np.arange(n)//2)
        s,v=group(480),group(162)
        t=dict(**v)
        v["y"]+=v["d"][:,None]*.4
        v["later"]=v["y"]+v["d"][:,None]*1.5+.1*rng.normal(size=v["y"].shape)
        t["y"]=v["later"].copy()
        info={}
        out=a.evaluate(s,v,t,info=info)
        self.assertEqual(len(out),48)
        for j,k in enumerate(a.KEYS):
            self.assertAlmostEqual(out["calibrated.gap."+k],info["validation_true"][2][j])
        v["later"]+=4*rng.normal(size=v["later"].shape)
        for k,w in a.evaluate(s,v,t).items():
            self.assertAlmostEqual(w,out[k])
        self.assertEqual(set(a.evaluate(s,v,t,rng)),set(out))
