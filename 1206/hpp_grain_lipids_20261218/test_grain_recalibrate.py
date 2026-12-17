import unittest
import grain_recalibrate as c
import numpy as np


class Recalibration(unittest.TestCase):
    def test_boot_rows(self):
        rng=np.random.default_rng(78785)
        n=100
        names=sorted({k for k,_ in c.CASES})
        m=rng.normal(size=(n,2))
        x=rng.normal(size=(n,len(names)))
        target={k:rng.normal(size=(n,2)) for _,k in c.CASES}
        target["pce_38:5"][:,1]+=m[:,0]*x[:,names.index("allbread")]
        v=dict(c=np.c_[np.ones(n),rng.normal(size=n)],logs=m)
        row=c.estimates(v,x,target,np.arange(n),names)
        self.assertEqual(len(row),len(c.CASES))
        self.assertGreater(row["allbread|pce_38:5"][2],.3)
