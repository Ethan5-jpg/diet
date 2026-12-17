import unittest
import serum_selection as p
import numpy as np


class CalibratedSample(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(37)
        self.x=rng.normal(size=(140,8))
        self.z=rng.normal(size=(190,8))
        self.v=rng.normal(size=(140,4))
        self.c=np.column_stack([np.ones(140),rng.normal(size=(140,3))])

    def test_first_order(self):
        target=self.x.mean(0)+.3
        w=p.tilt(self.x,target)
        self.assertAlmostEqual(w.sum(),1.)
        self.assertTrue((w>0.).all())
        self.assertLess(np.linalg.norm(w@self.x-target),.12)
        z=self.x-target
        k=-(w@z)/p.PENALTY
        u=np.exp(z@k)
        np.testing.assert_allclose(w,u/u.sum(),atol=2.e-6)

    def test_uniform(self):
        w=p.tilt(self.x,self.x.mean(0))
        np.testing.assert_allclose(w,1./len(w))
        np.testing.assert_allclose(w,p.tilt(self.x[:,:0],np.empty(0)))
        with self.assertRaises(ValueError):
            p.tilt(self.x,self.x.mean(0),penalty=0.)

    def test_frequency_weights(self):
        w=np.arange(140)%4+1
        ix=np.repeat(np.arange(len(w)),w)
        a=p.stats(self.c,self.v,w/w.sum())
        z=p.b.residual(self.c[ix],self.v[ix])
        ab=p.b.path(z[:,0],z[:,1],z[:,2:])[2]
        self.assertAlmostEqual(a["change"],ab[1]-ab[0])
        self.assertAlmostEqual(a["prior"],ab[0])
        x,m,l,y=self.v[ix].T
        ref=p.iv.paths(self.c[ix],x,l,m,y)
        self.assertAlmostEqual(a["outcome"],ref["stool_combined"])
        self.assertAlmostEqual(a["both"],ref["stool_alone"])

    def test_boot(self):
        out=p.run(self.c,self.v,self.x,self.z,(0,2,5,8),np.arange(140),np.arange(190),20)
        self.assertAlmostEqual(out["unweighted.ess"]["value"],140.)
        self.assertTrue(out["scores.mean_gap"]["value"]<out["unweighted.mean_gap"]["value"])


if __name__=="__main__":
    unittest.main()
