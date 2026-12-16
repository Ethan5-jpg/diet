import unittest
import serum_orthogonal_assay as z
import numpy as np
import pandas as pd


class AssayTests(unittest.TestCase):
    def test_training_scales(self):
        names=list(z.cross.BASIC)+["other","sparse"]
        rng=np.random.default_rng(888)
        t=pd.DataFrame(rng.uniform(1,8,size=(300,9)),columns=names)
        t.loc[:180,"sparse"]=np.nan
        w=z.design(t,names[::-1])
        a,ok=w(t)
        self.assertEqual(a.shape,(300,8))
        self.assertTrue(ok.all())
        t.loc[0,"total_c"]=-2.
        t.loc[2,"other"]=10000.
        v,yes=w(t)
        self.assertFalse(yes.iloc[0])
        np.testing.assert_allclose(a[3:],v[3:])
        self.assertLess(v[0,3],v[:,3].mean())
        self.assertLess(v[2,-1],3.)

    def test_extra(self):
        rng=np.random.default_rng(960)
        x=rng.normal(size=(200,30))
        y=x[:,3]+x[:,15]
        pred=z.cross.calibrate(x,y,x)
        np.testing.assert_allclose(x[:,:4].T@pred[:,4],0.,atol=1.e-9)
        r=z.cross.metrics(y,pred,x)
        self.assertGreater(r["gain_four"],0.)
        self.assertGreater(r["partial"],.8)
