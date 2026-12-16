import unittest
import fiber_tags as t
import numpy as np
import pandas as pd


class Tags(unittest.TestCase):
    def setUp(self):
        self.keys=[str(c)+":"+str(u) for c in range(46,54) for u in (1,2,3)
                   if str(c)+":"+str(u) not in t.PRIOR]

    def test_multiplicative_invariance(self):
        rng=np.random.default_rng(135)
        h=t.design(self.keys)
        w=rng.normal(size=(30,4))
        raw=w@h.T
        raw[0,:3]=np.nan
        raw[1,:8]=np.nan
        est=t.regress(raw,h)
        ok=np.isfinite(est).all(1)
        self.assertEqual(int(ok.sum()),29)
        self.assertTrue(np.allclose(est[ok],w[ok]))
        shift=rng.normal(size=30)
        changed=t.regress(raw+shift[:,None],h)
        self.assertTrue(np.allclose(changed[ok,1:],est[ok,1:]))
        self.assertTrue(np.allclose(changed[ok,0]-est[ok,0],shift[ok]))

    def test_held_data_cannot_change_reference(self):
        rng=np.random.default_rng(390)
        x=pd.DataFrame(np.exp(rng.normal(size=(200,len(self.keys)))),columns=self.keys)
        train=pd.Series(np.arange(len(x))<120)
        x["51:1"]=1.
        x.loc[:75,"52:2"]=0.
        a,cols=t.features(x,train)
        x.loc[~train]*=50
        b,other=t.features(x,train)
        self.assertEqual(cols,other)
        self.assertTrue(np.allclose(a.loc[train],b.loc[train]))
        self.assertFalse({"52:2","51:1"}&set(cols))
        with self.assertRaises(ValueError):
            t.design(self.keys+["51:1"])
