import unittest
import gcereal as d
import numpy as np
import pandas as pd


class Subtypes(unittest.TestCase):
    def test_reassignment(self):
        a=pd.DataFrame(dict(group=["cereal"]*5,short_food_name=[None]*5,
                  product_name=["Granola","Breakfast Fiber One","All bran","Corn flakes","Plain cereal"]))
        self.assertEqual(list(d.split(a)),["granola",*d.EXTRA])
        x=np.ones((120,len(d.NAMES)+4))
        x[:100,-5]=0
        x[:100,-4]=0
        y,n=d.collapse(x)
        np.testing.assert_allclose(x.sum(1),y.sum(1))
        self.assertIn("pooled_cereal",n)
        self.assertNotIn("corn_flakes",n)

    def test_delete_families(self):
        rng=np.random.default_rng(93284)
        n=71
        c=np.c_[np.ones(n),rng.normal(size=n)]
        x=rng.normal(size=(n,2))
        y=rng.normal(size=n)
        h=np.arange(n)//2
        w=np.array([1.,-1.])
        got=d.leave(c,x,y,h,w)
        z=np.c_[c,x]
        r=[w@np.linalg.lstsq(z[h!=k],y[h!=k],rcond=None)[0][-2:] for k in np.unique(h)]
        np.testing.assert_allclose(got,[min(r),max(r)])
