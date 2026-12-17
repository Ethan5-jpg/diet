import unittest
import numpy as np
import grain_pc_products as m


class ProductsTest(unittest.TestCase):
    def test_first_is_pre_adjustment(self):
        rng=np.random.default_rng(490)
        n=175
        c=np.ones((n,1))
        tx=rng.normal(size=(n,3))
        y=rng.normal(size=(n,2))
        s=rng.normal(size=(n,3))
        check=m.once(tx,s,y,c,np.c_[c,y[:,1]+tx[:,0]-tx[:,1]],c,np.arange(n),np.arange(n))
        a,b=check["base"],check["both"]
        np.testing.assert_allclose(a["paired"],b["paired"])
        np.testing.assert_allclose(a["external"],b["external"])
        np.testing.assert_allclose(a["paired"]*b["interaction"],b["internal_index"])
        np.testing.assert_allclose(a["paired"]*b["b"],b["internal_ab"])
        self.assertNotIn("internal_low",b)
