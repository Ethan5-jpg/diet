import unittest
import pe_grain_checks as f
import numpy as np
from unittest.mock import patch


class Checks(unittest.TestCase):
    def test_fixed_total(self):
        rng=np.random.default_rng(7977)
        n=136
        x=rng.gamma(1,1,(n,7))
        z=rng.normal(size=(n,4))
        d=rng.integers(0,2,n).astype(float)
        c=np.c_[np.ones(n),rng.normal(size=(n,3))]
        prior=rng.normal(size=n)
        prior[:7]=np.nan
        days=[np.tile(v,(6,1)) for v in np.c_[f.gr.three(x),np.full(n,1500)]]
        m=(c,d,np.arange(n)//2,x,z,{k:rng.normal(size=(n,2)) for k in f.serum.ENDPOINTS},
           prior,np.c_[np.full(n,np.log(1500)),rng.normal(size=(n,2))])
        old=f.st.signs
        with patch.object(f.st,"signs",lambda rows,scores:old(rows,scores,draws=39)):
            rows,_=f.serum.models(*m)
        test=f.family(m,rows,39)
        self.assertEqual(len(test),96)
        for k,v in f.evaluate(m,days).items():
            self.assertAlmostEqual(v,test[k]["beta"])
        self.assertEqual(len(f.evaluate(m,days,rng,True)),8)
