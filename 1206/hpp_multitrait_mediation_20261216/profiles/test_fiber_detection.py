import unittest
import fiber_detection as p
import numpy as np


class DetectionTests(unittest.TestCase):
    def test_train_frequency_only(self):
        x=np.array([[np.nan,1.,2.],[1.,1.,2.],[1.,np.nan,3.],[1.,1.,4.]])
        y=np.array([[0.,1.,np.nan],[np.nan,1.,2.]])
        cols,tr,ev=p.support(x,y,1.)
        self.assertEqual(cols.tolist(),[False,False,True])
        self.assertTrue(tr.all())
        self.assertEqual(ev.tolist(),[False,True])
        self.assertTrue(np.array_equal(cols,p.support(x,y*0,1.)[0]))
        cols,tr,ev=p.support(x,y,.75)
        self.assertEqual(tr.tolist(),[False,True,False,True])
        self.assertFalse(ev.any())

    def test_mask_only(self):
        rng=np.random.default_rng(4289)
        z=rng.normal(size=(480,22))
        z[rng.random(z.shape)<.1]=np.nan
        x,y=z[:300],z[300:]
        c=np.ones((len(x),1))
        gut=np.isnan(x[:,0]).astype(float)+rng.normal(size=len(x))*.5
        pred=p.indicator(x,y,c,gut)
        self.assertGreater(np.corrcoef(pred,np.isnan(y[:,0]).astype(float))[0,1],.5)
        self.assertTrue(np.array_equal(pred,p.indicator(x+200,y*2,c,gut)))
        with self.assertRaises(ValueError):
            p.indicator(np.nan_to_num(x),y,c,gut)

    def test_small_sample(self):
        import pandas as pd
        df=pd.DataFrame({p.FAM:np.arange(89)})
        res=p.estimates(df,{},(),np.ones(len(df),bool))
        self.assertEqual(res,dict(n=89,nf=89))
