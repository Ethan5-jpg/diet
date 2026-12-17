import unittest
import curve_panel as cr
import numpy as np


class Nonlinear(unittest.TestCase):
    def test_continuous_tails(self):
        x=np.arange(-100.,101.)
        u=cr.basis(x)
        self.assertAlmostEqual(u[:,0]@u[:,1],0.,places=7)
        np.testing.assert_allclose(np.diff(u[:15,1],n=2),0.,atol=1.e-10)
        np.testing.assert_allclose(np.diff(u[-15:,1],n=2),0.,atol=1.e-10)
        self.assertGreater(np.ptp(np.diff(u[:,1])),.01)

    def test_joint_terms(self):
        r=np.random.default_rng(4248)
        x,z,err=r.standard_normal((3,300))
        g=np.arange(len(x))//2
        y=cr.basis(x)[:,1]*z+.2*err
        mat=cr.tensor(cr.basis(x),cr.basis(z))
        np.testing.assert_allclose(mat[:,0],x*z)
        out=cr.estimate(np.ones((len(x),1)),x,z,y,g,r)
        self.assertEqual(out["joint"]["df"],4)
        self.assertEqual(out["extra"]["df"],3)
        self.assertLess(out["extra"]["score_p"],.01)


if __name__=="__main__":
    unittest.main()
