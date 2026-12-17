import unittest
import grain_flakes as f
import gbase as g
import numpy as np
import pandas as pd


class Cereal(unittest.TestCase):
    def test_diagnostics(self):
        n=106
        rng=np.random.default_rng(237513)
        t=pd.DataFrame({g.FAM:np.arange(n)//2})
        x=pd.DataFrame(dict(flakes=(np.arange(n)%4==0).astype(float),oatmeal=0.,granola=0.))
        v=dict(t=t,x=x,logs=rng.random(size=(n,2)))
        vals={k:rng.normal(size=(n,2)) for k in f.KEYS}
        vals[f.KEYS[0]][:6,0]=np.nan
        info=f.diagnostics(v,f.KEYS[0],vals)
        self.assertEqual(info["n"],100)
        self.assertEqual(info["exposed"],25)
        self.assertEqual(info["other_type"],"<10")
        self.assertAlmostEqual(info["lipid_r"],np.corrcoef(vals[f.KEYS[0]][6:,1],vals[f.KEYS[1]][6:,1])[0,1])
