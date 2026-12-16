import unittest
import fiber_partition as p
import numpy as np
import pandas as pd
from unittest.mock import patch
from inventory import FAM


class Composition(unittest.TestCase):
    def test_ratio(self):
        rng=np.random.default_rng(814)
        fat,lean=np.exp(rng.normal(size=(2,303)))
        v=np.c_[fat,lean,fat/(fat+lean)]
        y,err=p.components(v)
        self.assertLess(err,1.e-12)
        self.assertTrue(np.allclose(y[:,0]-y[:,1],y[:,2]))
        self.assertTrue(np.allclose(np.exp(y[:,0])+np.exp(y[:,1]),np.exp(y[:,3])))
        self.assertGreater(y[:,4].mean(),30.)
        v[0,0]=0
        with self.assertRaises(ValueError):
            p.components(v)

    def test_decomposition(self):
        rng=np.random.default_rng(181)
        n=400
        x=rng.normal(size=n)
        m=x+rng.normal(size=n)
        t=pd.DataFrame({FAM:np.arange(n)//2,"fiber":x,"m_fwd":m})
        s,err=p.components(np.c_[np.exp(-.4*m+rng.normal(size=n)),np.exp(.4*m+rng.normal(size=n)),
                                   30+2*rng.normal(size=n)])
        f=s.std(axis=0,ddof=1)
        cov=np.ones((n,1))
        parts={"full":(cov,s),"earlier":(cov,s*.6),"change":(cov,s*.4)}
        with patch.object(p,"inputs",return_value=(parts,f,err)):
            v=p.estimate(t,{},"diary")["models"]
        self.assertLess(v["full"]["log_ratio"]["ab"],-.15)
        self.assertAlmostEqual(v["full"]["log_ratio"]["natural"],
            v["full"]["log_fat"]["natural"]-v["full"]["log_lean"]["natural"])
        self.assertAlmostEqual(v["change"]["log_ratio"]["ab"],.4*v["full"]["log_ratio"]["ab"])
