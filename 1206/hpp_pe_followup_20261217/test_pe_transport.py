import unittest
import pe_transport as tr
import numpy as np


class Transport(unittest.TestCase):
    def test_products(self):
        rng=np.random.default_rng(3754)
        n=150
        x=rng.normal(size=n)
        d=rng.integers(0,2,n)
        c=np.c_[np.ones(n),rng.normal(size=n)]
        m=np.c_[x+.2*x*d,-x*d]+.5*rng.normal(size=(n,2))
        a=tr.a_slopes(c,d,x,m)
        y=3.*m[:,0]+2*m[:,1]*d-.7*x*m[:,1]+rng.normal(size=n)
        z=tr.paths.paths(c,d,x,m,y,["A","B"])
        v=tr.products(a,z,["A","B"])
        for k,w in v.items():
            self.assertAlmostEqual(z[k.replace(".mod",".mediated")],w)

    def test_fit(self):
        rng=np.random.default_rng(21818)
        def cohort(n):
            q=rng.normal(size=(n,6))
            d=rng.integers(0,2,n).astype(float)
            x=.65*q[:,0]+.35*q[:,1]+rng.normal(size=n)*.35
            m=np.c_[.5*x,.2*x,.3*x,-.1*x]+rng.normal(size=(n,4))
            c=np.c_[np.ones(n),rng.normal(size=(n,2))]
            y=np.c_[rng.normal(size=n),.5*m[:,0]+rng.normal(size=n)]
            return dict(x=x,m=m,q=q,d=d,g=np.arange(n)//2,c=c,shared=c,full=c,y=y)
        a,b=cohort(690),cohort(120)
        meta={}
        ans=tr.evaluate(a,b,meta=meta)
        self.assertGreater(tr.calibration(a,"parallel")["all"]["gain"],.4)
        self.assertEqual(meta["calibrated.triad"]["target"],120)
        for _ in range(5):
            self.assertEqual(set(tr.evaluate(a,b,rng)),set(ans))
        self.assertEqual(sum(k.endswith((".mid",".gap.mod")) for k in ans),80)
