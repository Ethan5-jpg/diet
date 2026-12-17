import unittest
import numpy as np
from unittest.mock import patch
import pe_grain_serum as f


class RealSerum(unittest.TestCase):
    def test_reparameterization(self):
        rng=np.random.default_rng(771)
        n=168
        d=rng.integers(0,2,n).astype(float)
        c=np.c_[np.ones(n),rng.normal(size=(n,3))]
        g=np.arange(n)//2
        x=rng.normal(size=(n,3))
        z=rng.normal(size=n)
        y=(x[:,1]-x[:,0])*z*d+.2*rng.normal(size=n)
        a,s=f.contrast(c,x,z,d,y,g)
        self.assertEqual(len(s),n//2)
        design=np.c_[c,z,d,z*d,x,d[:,None]*x]
        terms=np.c_[x*z[:,None],x*(d*z)[:,None]]
        b,u,*_=f.p.st.fit(design,terms,y,g)
        self.assertAlmostEqual(a["veg"]["beta"],b[3])
        self.assertAlmostEqual(a["grain"]["beta"],b[4])
        self.assertAlmostEqual(a["swap"]["beta"],b[4]-b[3])
        self.assertAlmostEqual(a["swap"]["se"],np.linalg.norm(u[:,4]-u[:,3]))

    def test_families(self):
        rng=np.random.default_rng(791)
        n=120
        d=rng.integers(0,2,n).astype(float)
        c=np.c_[np.ones(n),rng.normal(size=(n,3))]
        prior=rng.normal(size=n)
        prior[[0,3,5,8]]=np.nan
        r=(c,d,np.arange(n)//2,rng.gamma(1,1,(n,7)),rng.normal(size=(n,4)),
           {k:rng.normal(size=(n,2)) for k in f.ENDPOINTS},prior,rng.normal(size=(n,3)))
        old=f.st.signs
        with patch.object(f.st,"signs",lambda rows,scores:old(rows,scores,draws=39)):
            rows,a=f.models(*r)
        self.assertEqual([k[0] for k in a],[96,192,24])
        self.assertEqual(rows["both.triad.PE.change"]["n"],116)
