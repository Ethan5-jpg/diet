import unittest
from contextlib import redirect_stdout
from io import StringIO
import gbase as g
import grain_bread as b
import numpy as np
import pandas as pd


class Bread(unittest.TestCase):
    def test_gap(self):
        rng=np.random.default_rng(932737)
        n=133
        h=np.arange(n)
        h[-1]=h[0]
        m=rng.normal(size=(n,2))
        x=rng.normal(size=n)
        y=np.c_[rng.normal(size=n),x*m[:,0]+.1*rng.normal(size=n)]
        y[92:,0]=np.nan
        c=np.c_[np.ones(n),rng.normal(size=(n,5))]
        v=dict(t=pd.DataFrame({g.FAM:h}),family=h,c=c,basic=c,x=pd.DataFrame({"bread":x}),
               molecules={"pce_38:5":y},logs=m)
        with redirect_stdout(StringIO()):
            z=b.coverage(v)
        self.assertEqual(z["rows"]["later_only"]["n"],41)
        self.assertEqual(z["rows"]["other_families"]["n"],40)
        self.assertGreater(z["rows"]["full"]["E"]["beta"],.55)
