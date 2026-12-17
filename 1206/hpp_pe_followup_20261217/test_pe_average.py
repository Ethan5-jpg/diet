import unittest
import pe_average as f
from test_pe_grain_early import studies
import numpy as np


class Average(unittest.TestCase):
    def test_prior(self):
        rng=np.random.default_rng(9316)
        s=studies(708,rng)
        t=studies(136,rng)
        t["common"]=t["c"]
        t["y36"][:7]=np.nan
        t["q"][1:4,0]=np.nan
        old=f.grain.evaluate(s,t)
        new=f.evaluate(s,t)
        for k in ("triad",*f.p.LABELS,"joint"):
            b="PE."+k
            self.assertAlmostEqual(new["swap."+b+".reference"],
                old[b+".stable.mid"]+t["d"].mean()*old[b+".gap.mid"])
        self.assertEqual(set(new),set(f.evaluate(s,t,rng)))

    def test_equivalence(self):
        rng=np.random.default_rng(9317)
        n=400
        x=rng.normal(size=(n,2))
        d=rng.integers(0,2,n).astype(float)
        c=np.c_[np.ones(n),rng.normal(size=n)]
        m=rng.normal(size=(n,1))+.35*x[:,:1]
        y=.2*x[:,0]-.5*m[:,0]+c[:,1]+d
        vals,a,b=f.slopes(c,d,x,m,c,d,x,m,y)
        np.testing.assert_allclose(b,-.5)
        for term,v in vals.items():
            self.assertLess(v[0],0.)
        self.assertAlmostEqual(vals["reference"][0],vals["average"][0])
