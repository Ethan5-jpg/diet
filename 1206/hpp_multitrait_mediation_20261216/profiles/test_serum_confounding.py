import unittest
from itertools import product
import serum_confounding as p
import numpy as np


class OmittedFactor(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(729)
        self.c=np.column_stack([np.ones(190),rng.normal(size=(190,4))])
        x,m,l,y=rng.normal(size=(4,190))
        x+=.4*l
        m+=.3*x-.2*l
        y+=.6*m+.4*l
        self.data=np.column_stack([x,m,l,y])

    def test_exact_omission(self):
        x,m,l,y=self.data.T
        theta,s,axes=p.residuals(self.c,x,m,y)
        rho=p.factor(self.c,axes,l)
        long=p.residuals(np.column_stack([self.c,l]),x,m,y)[0]
        np.testing.assert_allclose(p.shift(theta,s,rho),long)
        np.testing.assert_allclose(p.shift(theta,s,-rho),long)

    def test_corners(self):
        a=np.array([.4,-.1])
        sd=np.array([.75,1.5])
        for cap in (0,.1,.25,.5):
            z=[np.prod(p.shift(a,sd,np.sqrt(cap)*np.array(v))) for v in product([-1,1],repeat=3)]
            np.testing.assert_allclose(p.bounds(a,sd,cap),[min(z),max(z)])
        with self.assertRaises(ValueError):
            p.bounds(a,sd,1.)

    def test_tipping(self):
        a=np.array([.3,.15])
        s=np.array([.8,1.3])
        x,y=p.tipping(a,s)
        self.assertAlmostEqual(p.bounds(a,s,min(x,y))[0],0.)
        self.assertGreater(p.bounds(a,s,min(x,y)*.95)[0],0.)
        np.testing.assert_allclose(p.tipping(a*5.,s*5.),p.tipping(a,s))

    def test_family_draws(self):
        r=p.run(self.c,self.data,np.repeat(np.arange(95),2),45)
        for key in ("level","adjusted"):
            v=lambda name:r[key+"."+name]["value"]
            self.assertAlmostEqual(v("a")*v("b"),v("path"))
            self.assertAlmostEqual(v("tip_path"),min(v("tip_a"),v("tip_b")))


if __name__=="__main__":
    unittest.main()
