import unittest
import numpy as np
import pandas as pd
import grain_ceramide as a


class TestCoverage(unittest.TestCase):
    def test_incomplete(self):
        rng=np.random.default_rng(805)
        n=120
        c=np.c_[np.ones(n),rng.uniform(size=n)]
        x=rng.normal(size=n)
        m=rng.normal(size=(n,2))
        v=dict(c=c,basic=c,logs=m,x=pd.DataFrame(dict(bread=x)),family=np.arange(n))
        y=np.c_[rng.normal(size=n),x*m[:,1]+.1*rng.normal(size=n)]
        y[:45,0]=np.nan
        y[-13:,1]=np.nan
        freq,rows=a.diagnostic(v,"bread",y)
        self.assertEqual(freq["both"],62)
        self.assertEqual(rows["all_late"]["n"],107)
        self.assertEqual(rows["fresh"]["n"],45)
        self.assertLess(rows["flag"]["B"]["p"],1.e-5)
