import pe_sensitivity as s
import pe_stats as st
import unittest
import numpy as np


class ModelChecks(unittest.TestCase):
    def test_leave_family_out(self):
        rng=np.random.default_rng(492)
        n=128
        g=np.arange(n)//2
        f=s.cv.folds(g,s.SEED)
        x=rng.normal(size=(n,5))
        a=rng.integers(0,2,n)
        b=a.copy()
        b[f==0]=1-b[f==0]
        pa=s.propensity(x,a,g)
        pb=s.propensity(x,b,g)
        self.assertTrue(np.allclose(pa[f==0],pb[f==0]))
        self.assertGreater(abs(pa-pb).max(),1.e-4)

    def test_models(self):
        rng=np.random.default_rng(8754)
        n=140
        g=np.arange(n)//2
        x,z=rng.normal(size=(2,n))
        d=rng.integers(0,2,n)
        base=rng.normal(size=n)
        y=.2*base-.8*x*z*d+.2*rng.normal(size=n)
        age=rng.normal(size=(n,3))
        c=np.c_[np.ones(n),age]
        v=s.models(c,x,d,z,np.c_[base,y],g,age,rng.normal(size=(n,3)),np.ones(n))
        self.assertEqual(len(v),13)
        h=st.single(c,x,d,z,y-base,g)[0]["gap"]
        for k in ("beta","se"):
            self.assertAlmostEqual(h[k],v["change.weighted"][k])
        self.assertLess(v["conditioned.main"]["jack"]["ci"][1],-.5)
        q=np.c_[c,x,z,d,x*z,x*d,z*d,x*z*d]
        w=np.arange(1,n+1)**.5
        b=np.linalg.lstsq(q*w[:,None],w*y,rcond=None)[0]
        self.assertAlmostEqual(b[-1],s.fit(c,x,d,z,y,g,w*w)["beta"])
