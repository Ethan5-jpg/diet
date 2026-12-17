import unittest
import numpy as np
import pe_family_loss as f


class GroupCheck(unittest.TestCase):
    def test_predictions_from_other_families(self):
        rng=np.random.default_rng(928105)
        a=np.c_[np.ones(80),rng.normal(size=(80,7))]
        g=np.arange(80)
        g[:11]=g[:11]//3
        y=rng.normal(size=80)
        u=f.errors(a,y,f.blocks(g))
        for k in np.unique(g):
            q=g!=k
            pred=a[~q]@np.linalg.lstsq(a[q],y[q],rcond=None)[0]
            np.testing.assert_allclose(u[~q],y[~q]-pred,atol=1.e-10)

    def test_retrain_and_assign(self):
        rng=np.random.default_rng(47661)
        n=100
        x=rng.normal(size=n)
        d=np.arange(n)%2
        c=np.c_[np.ones(n),d,rng.normal(size=n)]
        z=f.panel.markers(rng.lognormal(-6,1.5,(n,3)))
        g=np.arange(n)//2
        y=x*d*(z[:,2]-2.)+.4*rng.normal(size=n)
        data=f.estimate(c,x,d,z,g,y)
        rows=data["rows"]
        self.assertEqual(data["first"],[0,0,50])
        self.assertAlmostEqual(rows["E.low"]["beta"],rows["E.low"]["equal"])
        self.assertGreater(rows["E.share"]["beta"],50.)
        self.assertAlmostEqual(sum(rows[k+".share"]["beta"] for k in "RBE"),
                               rows["parallel.low"]["beta"])
