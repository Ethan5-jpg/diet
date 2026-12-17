import unittest
import community_serum as cs
import repeat_tg as tg
import numpy as np


class Serial(unittest.TestCase):
    def test_rotation(self):
        r=np.random.default_rng(704)
        c=np.c_[np.ones(140),r.normal(size=140)]
        x=r.normal(size=140)
        u=r.normal(size=(140,6))+x[:,None]
        y=x*(u[:,0]-3*u[:,1])+r.normal(size=140)
        q=np.linalg.qr(r.normal(size=(6,6)))[0]
        a=cs.contrasts(c,x,u,y)
        b=cs.contrasts(c,x,u@q,y)
        for k in a:
            self.assertAlmostEqual(a[k],b[k])
        self.assertAlmostEqual(a["mediated"],a["high"]-a["low"])
        self.assertAlmostEqual(cs.overlap(u,u@q)["shared"],1.)

    def test_first_last(self):
        r=np.random.default_rng(412)
        c=np.ones((100,1))
        x,h=r.normal(size=(2,100))
        y=r.normal(size=(100,3))
        y[:,2]+=2*x*h
        f=tg.series(c,x,h,y,np.arange(100)//2)
        self.assertGreater(f["baseline.difference"]["beta"],1.5)
        self.assertAlmostEqual(f["change_last"]["beta"]-f["change_first"]["beta"],
                               f["levels.difference"]["beta"])


if __name__=="__main__":
    unittest.main()
