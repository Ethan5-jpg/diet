import unittest
import numpy as np
import pe_pair_roles as f


class PairInteraction(unittest.TestCase):
    def test_isolate_product_and_balance(self):
        rng=np.random.default_rng(37201)
        n=190
        c=np.c_[np.ones(n),rng.normal(size=n)]
        raw=rng.lognormal(-5,2,(n,3))
        raw[rng.random(raw.shape)<.1]=0.
        x=rng.normal(size=n)
        d=(rng.random(n)>.5).astype(float)
        g=np.arange(n)//2
        axes=f.definitions(raw)
        z,a=axes["product"]
        r,b,e=a.T
        np.testing.assert_allclose(z,r*e)
        gates=np.c_[np.ones(n),x,d,d*x]
        y=(gates*(.2*r-.1*b+.5*e)[:,None]).sum(1)+.3*r*e
        y+=d*x*r*e*.7+rng.normal(size=n)*.01
        sig=rng.choice([-1,1],(59,g.max()+1))
        fit,gaps,_,v=f.analyze(c,x,d,raw,y,g,sig)
        self.assertAlmostEqual(fit["product"]["beta"],.7,delta=.02)
        self.assertAlmostEqual(fit["curved"]["beta"],.7,delta=.02)
        self.assertEqual(v.shape,(59,))
        self.assertEqual(set(gaps),{"T","E"})
        z,a=axes["balance"]
        w=f.p.io.dosage(np.log((raw[:,2]+.0001)/(raw[:,0]+.0001)))
        np.testing.assert_allclose(z,w,atol=1.e-10)
