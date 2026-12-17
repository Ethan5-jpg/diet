import unittest
import numpy as np
import pe_source_tests as s


class SourceDifferences(unittest.TestCase):
    def test_correlated_responses(self):
        rng=np.random.default_rng(52184)
        n=420
        g=np.arange(n)//2
        d=rng.integers(0,2,n).astype(float)
        x=rng.gamma(2,2,(n,5))
        y=rng.normal(size=(n,4))
        y[:,2]+=x[:,1]*(1+d)+.9*y[:,1]
        c=np.c_[np.ones(n),rng.normal(size=n)]
        r=s.contrasts(c,x,y,g,d)
        a=r["gap"]["E_B"]
        b=s.contrasts(c,x,np.c_[y[:,:2],y[:,2]-y[:,1],y[:,3]],g,d)
        for key in ("se","beta","p"):
            self.assertAlmostEqual(a[key],b["gap"]["E"][key])
        self.assertAlmostEqual(a["beta"],r["yes"]["E_B"]["beta"]-r["no"]["E_B"]["beta"])
        self.assertGreater(a["beta"],.8)
