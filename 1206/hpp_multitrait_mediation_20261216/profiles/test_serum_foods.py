import unittest
import serum_foods as f
import numpy as np
import pandas as pd


class FoodTests(unittest.TestCase):
    def test_codes(self):
        v=pd.DataFrame()
        for k in f.FREQUENCY:
            v["diet_"+k+"_intake"]=[-1,0,3,5]
        for k in f.CATEGORIES:
            v["diet_"+k]=[1,0,3,-3]
        for k in f.DRINKS:
            main,choice=f.co.fields(k)
            v[main]=[np.nan,2,4,np.nan]
            v[choice]=[-10,np.nan,-1,-3]
        y=f.encode(v)
        self.assertTrue(np.isnan(y.beef.iloc[0]))
        self.assertAlmostEqual(y.water.iloc[0],np.log1p(.5))
        self.assertTrue(y.water.iloc[-2:].isna().all())
        self.assertEqual(y.vegetarian_indicator1.sum(),1)

    def test_no_test_dependence(self):
        rng=np.random.default_rng(294)
        v=rng.normal(size=(305,19))
        x=v[:,1]+rng.normal(size=len(v))
        w=rng.normal(size=(75,19))
        a,ma=f.model(v,x,w)
        w[0,:]+=1.e6
        b,mb=f.model(v,x,w)
        self.assertEqual(ma,mb)
        np.testing.assert_allclose(a[1:],b[1:])

    def test_retention(self):
        rng=np.random.default_rng(491)
        n=140
        y=pd.DataFrame(rng.normal(size=(n,3)),columns=["micro","serum0","serum1"])
        y[f.m.FAM]=np.arange(n)
        c=np.ones((n,1))
        x=pd.Series(rng.normal(size=n))
        adj=pd.DataFrame({"proxy":x+rng.normal(size=n)})
        a=f.one(y,c,x)
        b=f.one(y,c,x,adj)
        self.assertAlmostEqual(a["retained"],1.)
        self.assertLess(b["retained"],.9)
