import unittest
import pe_item_days as w
import numpy as np


class JointDiary(unittest.TestCase):
    def test_scales(self):
        rng=np.random.default_rng(67175)
        n=200
        f=rng.normal(size=(n,3))
        d=rng.integers(0,2,n)
        z=rng.normal(size=n)
        x1,_,x2=w.p.io.dosage(f).T
        y=(.7*(x1+x2)/2-.4*(x1-x2))*w.p.io.dosage(z)*d
        c=np.c_[np.ones(n),rng.normal(size=n)]
        b=w.estimate(c,d,y,z,f,True)
        self.assertAlmostEqual(b["full_common"],.7)
        self.assertAlmostEqual(b["full_difference"],-.4)

    def test_days(self):
        rng=np.random.default_rng(17725)
        n=124
        d=rng.integers(0,2,n)
        a=rng.normal(size=(n,5))
        b=a.copy()
        b[90:]+=rng.normal(size=(34,5))
        logs=list(np.stack([a,b],axis=2))
        f=rng.normal(size=n)
        f[:10]=np.nan
        args=(logs,np.arange(n)<90,f,rng.normal(size=(n,2)),np.ones((n,1)),
              d,rng.normal(size=(n,2)),np.arange(n)//2)
        original=w.run(args)
        self.assertEqual(len(original),48)
        self.assertEqual(set(original),set(w.run(args,rng,True)))
