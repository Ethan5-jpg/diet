import unittest
import gassay as u
import numpy as np
import pandas as pd


class Assay(unittest.TestCase):
    def test_fresh(self):
        rng=np.random.default_rng(250105)
        x=rng.normal(size=140)
        c=np.c_[np.ones(140),rng.normal(size=(140,4))]
        m=rng.normal(size=(140,2))
        y=rng.normal(size=(140,2))
        y[:,1]+=x*m[:,0]
        y[:15,0]=np.nan
        y[-12:,1]=np.nan
        v=dict(x=pd.DataFrame({"bread":x}),c=c,logs=m,family=np.arange(140)//2)
        self.assertEqual(u.individual(v,"bread",y,"all")["n"],128)
        self.assertEqual(u.individual(v,"bread",y,"conditioned")["n"],113)
        self.assertGreater(u.individual(v,"bread",y,"delta")["modify"]["E"]["beta"],.4)
