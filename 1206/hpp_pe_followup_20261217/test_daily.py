import unittest
import numpy as np
import pe_magnitude as mag
import pe_day_boot as day


class Diaries(unittest.TestCase):
    def test_constant(self):
        rng=np.random.default_rng(5808)
        u=np.ones((7,2))
        v=np.ones((4,2))*4
        a=mag.diff(u,v,rng)
        for k,r in (("magnitude",3.),("three",3.),("cross",9.),("corrected",9.),("daily",0.)):
            self.assertTrue(np.allclose(a[k],r))

    def test_noise(self):
        # Independent Gaussian days, zero true mean change.
        rng=np.random.default_rng(5809)
        q=[mag.diff(rng.normal(size=(6,1)),rng.normal(size=(8,1)),rng) for i in range(1200)]
        self.assertGreater(np.mean([z["delta"]**2 for z in q]),.24)
        for k in ("corrected","cross"):
            self.assertLess(abs(np.mean([z[k] for z in q])),.05)

    def test_synchronized(self):
        rng=np.random.default_rng(5810)
        n=146
        d=rng.integers(0,2,n)
        x,y,z,t,w=rng.normal(size=(5,n))
        g=np.arange(n)
        c=np.c_[np.ones(n),t]
        raw=[np.repeat(v,4) for v in x]
        data=raw,x,np.c_[z,w],c,d,g,np.c_[y,y-x*z*d+.05*w]
        a,b=[day.evaluate(data,np.random.default_rng(771),r) for r in (True,False)]
        for k in a:
            self.assertAlmostEqual(a[k],b[k])
            if k.endswith("difference"):
                self.assertAlmostEqual(a[k],0.)
