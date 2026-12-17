import unittest
import pe_item_tracking as m
import numpy as np
import pandas as pd


class PreparationTracking(unittest.TestCase):
    def test_change_and_differences(self):
        rng=np.random.default_rng(3855)
        n=560
        g=np.arange(n)//2
        c=np.c_[np.ones(n),rng.normal(size=n)]
        pre=pd.DataFrame(rng.normal(size=(n,len(m.MAIN))),columns=m.MAIN)
        post=pre+rng.normal(size=pre.shape)
        a=(post-pre).hot_weight.to_numpy()
        d=rng.integers(0,2,n).astype(float)
        delta=rng.normal(size=(n,4))
        delta[:,2]-=a
        delta[:,3]+=a*d
        post.loc[8:10,"salad_weight"]=np.nan
        v=m.analyze(pre,post,c,g,delta,np.arange(n)<520,d)
        self.assertEqual(v["joint"]["hot_weight.adolescentis"]["n"],557)
        self.assertEqual(v["slopes"]["hot_weight.adolescentis"]["n"],560)
        self.assertLess(v["contrast"]["hot_weight.adolescentis-rectale"]["ci"][1],-1.)
        self.assertGreater(v["history"]["hot_weight.rectale"]["ci"][0],.5)
