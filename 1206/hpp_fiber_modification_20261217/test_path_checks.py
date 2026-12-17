import unittest
import numpy as np
import tg_path as tg
import product_agreement as product


class Diagnostics(unittest.TestCase):
    def test_mediated_interaction(self):
        r=np.random.default_rng(4287)
        v=r.normal(size=(230,4))
        v[:,2]+=.4*v[:,0]
        x,_,h,_=tg.io.dosage(v).T
        c=np.ones((len(x),1))
        prior=r.normal(size=len(x))
        y=.4*x-.2*h+.6*x*h+.1*prior
        ans=tg.effects(c,v,np.c_[prior,y])
        self.assertAlmostEqual(ans["conditioned.shannon_product"],.6)
        self.assertAlmostEqual(ans["conditioned.via_h_both"],.6*ans["conditioned.via_h_a"])
        self.assertAlmostEqual(ans["follow.via_h_both"]-ans["prior.via_h_both"],
                               ans["change.via_h_both"])

    def test_influence(self):
        r=np.random.default_rng(241)
        x,y,z=r.normal(size=(3,88))
        g=np.r_[np.arange(82),np.arange(6)]
        x[-1]=99.
        y[-1]=91.
        q=product.diagnose(x,y,g)
        self.assertLess(q["lo"],.5)
        self.assertGreater(q["share"],.90)
        b=product.reassign(x,x,z,g)
        self.assertEqual(b["fraction"],1.)
        np.testing.assert_allclose(b["range"],1.)


if __name__=="__main__":
    unittest.main()
