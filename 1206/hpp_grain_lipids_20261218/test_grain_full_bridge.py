import unittest
import numpy as np
import pandas as pd
import grain_full_bridge as b


class TestBridgeGrid(unittest.TestCase):
    def test_grid(self):
        rng=np.random.default_rng(2194)
        def make(n):
            z=rng.normal(size=(n,4))
            return dict(c=np.c_[np.ones(n),z[:,0]],logs=z[:,2:],
                        x=pd.DataFrame(dict(bread=z[:,1],flakes=(z[:,1]>0).astype(float))),
                        family=np.arange(n)//2)
        t,s=make(128),make(820)
        y=rng.normal(size=(128,2))
        y[:6,0]=np.nan
        for key in t["x"]:
            detail=b.equations(t,s,key,y)
            full=b.d.contrast(b.d.eq(t,s,y,[key]),np.ones(1),3623)
            for field in ("indirect","index"):
                for code in ("E","B"):
                    a,z=detail[code][field],full[field][code]
                    self.assertAlmostEqual(a["beta"],z["value"])
                    self.assertAlmostEqual(a["p"],z["p"])
