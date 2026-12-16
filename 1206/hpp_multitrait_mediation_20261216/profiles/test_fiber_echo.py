import unittest
import fiber_echo as q
import numpy as np
import pandas as pd
from inventory import FAM
from paths import zscore


class Error(unittest.TestCase):
    def test_no_error_and_infeasible(self):
        rng=np.random.default_rng(413)
        n=1000
        c=np.column_stack([np.ones(n),rng.normal(size=n)])
        x,m,p,y=rng.normal(size=(4,n))
        m+=x+p
        y+=m+p
        r,b=q.adjusted_error(c,x,m,p,y,np.zeros(n))
        self.assertEqual(r,1)
        left=np.linalg.lstsq(np.column_stack([c,p,x]),m,rcond=None)[0][-1]
        right=np.linalg.lstsq(np.column_stack([c,p,x,m]),y,rcond=None)[0][-1]
        self.assertAlmostEqual(b,left*right)
        self.assertIsNone(q.adjusted_error(c,x,m,p,y,np.full(n,100))[1])

    def test_reliability(self):
        rng=np.random.default_rng(763)
        n=30000
        c=np.ones((n,1))
        x,p,e,w=rng.normal(size=(4,n))
        m=x+p+e
        y=p+w
        noise=rng.normal(size=(n,3))*2
        baseline=p+noise.mean(1)
        v=noise.var(1,ddof=1)/3
        r,b=q.adjusted_error(c,x,m,baseline,y,v)
        self.assertLess(abs(r-3/7),.025)
        self.assertLess(abs(b),.04)
        self.assertGreater(q.adjusted_error(c,x,m,baseline,y,v*0)[1],.2)

    def test_change_units(self):
        t=pd.DataFrame({"sos0":np.arange(100.),"sos2":np.arange(100.)*2})
        p,y=q.measures(t,"main")
        self.assertLess(p.std(),.6)
        self.assertAlmostEqual(y.std(ddof=1),1)
