import unittest
import serum_persistence as p
import numpy as np


class LagSensitivity(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(2409)
        z=rng.normal(size=(180,4))
        self.c=np.column_stack([np.ones(180),rng.normal(size=(180,3))])
        z[:,1]+=.5*z[:,0]
        z[:,2]+=.8*z[:,1]
        z[:,3]+=.5*z[:,2]+.15*z[:,1]
        self.data=z
        self.r=p.b.residual(self.c,z)
        self.pt=p.residual_paths(self.r)

    def test_adjusted_crossproduct(self):
        x,u,l,y=self.r.T
        d=self.r[:,:3]
        e=l-d[:,:2]@np.linalg.lstsq(d[:,:2],l,rcond=None)[0]
        for reliability in (.5,.8,1.):
            k=d.T@d
            k[2,2]-=(1-reliability)*(e@e)
            beta=np.linalg.solve(k,d.T@y)[1]
            self.assertAlmostEqual(p.corrected(self.pt,reliability),beta*(x@u)/(x@x))

    def test_extremes(self):
        z=self.pt
        self.assertEqual(z["carry_0"],z["follow"])
        self.assertAlmostEqual(z["carry_100"],z["change"])
        self.assertAlmostEqual(p.corrected(z,1.),z["stool_combined"])
        self.assertIsNone(p.corrected(z,z["partial_r2"]))
        self.assertAlmostEqual(p.corrected(z,p.zero_point(z)),0.)
        self.assertIsNone(p.zero_point(dict(z,follow=0.)))
        self.assertIsNone(p.zero_point(dict(z,prior=-z["prior"])))

    def test_known_measurement_error(self):
        # Orthogonal innovations, X -> U -> L -> Y. No residual U -> Y.
        x,e1,e2,e3,e4=np.linalg.qr(
            np.random.default_rng(12).normal(size=(250,5)))[0].T
        u=x+e1
        l=u+e2
        r=np.column_stack([x,u,l+.5*e3,.5*l+e4])
        z=p.residual_paths(r)
        self.assertAlmostEqual(z["stool_combined"],.1)
        self.assertAlmostEqual(p.corrected(z,.8),0.)

    def test_reference(self):
        r=p.study(self.c,self.data,np.arange(len(self.data)),75)
        z=p.iv.calculations(self.c,self.data)
        self.assertAlmostEqual(r["stats"]["stool_combined"]["value"],z["stool_combined"])
        self.assertEqual(r["reliability"]["100"]["valid"],75)


if __name__=="__main__":
    unittest.main()
