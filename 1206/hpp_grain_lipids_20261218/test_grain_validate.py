import unittest
import gbase as g
import gproxy as z
import numpy as np
import pandas as pd


class Proxy(unittest.TestCase):
    def test_family(self):
        rng=np.random.default_rng(623429)
        n=220
        h=np.arange(n)//2
        u={}
        for k in g.p.co.FOODS:
            main,choice=g.p.co.fields(k)
            u[main]=rng.integers(1,10,size=n)
            u[choice]=[None]*n
        u["diet_bread_type"]=[[k] for k in rng.integers(1,5,size=n)]
        u["diet_cereal_type"]=[[k] for k in rng.integers(1,5,size=n)]
        q=pd.DataFrame(u)
        y=z.features(q)[:,:2]
        pred,ref=z.cross(q,h,y)
        self.assertLess(np.mean((y-pred)**2),np.mean((y-ref)**2))
        y2=y.copy()
        y2[:2]+=20
        p2,r2=z.cross(q,h,y2)
        np.testing.assert_allclose(p2[:2],pred[:2])
        np.testing.assert_allclose(r2[:2],ref[:2])
