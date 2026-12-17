import unittest
import numpy as np
import pe_history_timing as f


class PairedStool(unittest.TestCase):
    def test_joint_signal_and_order(self):
        rng=np.random.default_rng(73915)
        n=172
        c=np.c_[np.ones(n),rng.normal(size=n)]
        x=rng.normal(size=n)
        d=np.arange(n)%2
        z=rng.normal(size=(n,2))
        g=np.arange(n)//2
        y=(x*d)*(z[:,0]-.25*z[:,1])+x*z[:,1]*.50+rng.normal(size=n)*.01
        a=f.evaluate(c,x,d,z,y,g,.80)
        b=f.evaluate(c,x,d,z[:,::-1],y,g,.80)
        self.assertAlmostEqual(a["yes.joint_sum"]["beta"],1.,delta=.01)
        self.assertAlmostEqual(a["yes.joint_diff"]["beta"],.60,delta=.01)
        self.assertAlmostEqual(a["gap.joint_diff"]["beta"],1.,delta=.01)
        for k in ("yes","no","gap"):
            for name in ("difference","joint_diff"):
                self.assertAlmostEqual(a[k+"."+name]["beta"],-b[k+"."+name]["beta"])
                self.assertAlmostEqual(a[k+"."+name]["se"],b[k+"."+name]["se"])

    def test_common_unit(self):
        a=np.arange(101,dtype=float)
        values,levels=f.fixed(np.c_[a,a+4],a,np.array([25.,75.]))
        self.assertAlmostEqual(levels[1],values[75,0])
        self.assertAlmostEqual(levels[1],values[71,1])
