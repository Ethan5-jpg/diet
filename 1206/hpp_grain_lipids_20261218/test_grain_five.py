import unittest
import gbase as g
import gsplit as s
import g_replay as rep
import grain_change as ch
import numpy as np


class Split(unittest.TestCase):
    def test_decomposition(self):
        rng=np.random.default_rng(71422)
        n=246
        x=rng.exponential(size=(n,9))
        y=x[:,3]-.5*x[:,0]+rng.normal(size=n)
        c=np.c_[np.ones(n),rng.normal(size=n)]
        group=np.arange(n)//2
        names=tuple(g.OFFICIAL)
        v=s.estimates(c,group,x,y,names)
        b,inf,*_=g.p.st.fit(c,s.pooled(x),y,group)
        self.assertAlmostEqual(b[1]-b[0],v["broad"]["beta"])
        self.assertAlmostEqual(np.linalg.norm(inf[:,1]-inf[:,0]),v["broad"]["se"])
        self.assertAlmostEqual(sum(a["part"] for a in v["swap"].values()),b[1]-b[0])
        self.assertAlmostEqual(sum(a["projection"] for a in v["swap"].values()),1.)
        self.assertEqual(len(v["difference"]),10)
        out=ch.models(c,group,x,rng.exponential(size=x.shape),rng.normal(size=(n,2)),
                      np.c_[y,rng.normal(size=n)],names)
        self.assertEqual(len(out),4)
        self.assertIn("holm",out["delta"]["B"]["swap"]["side"])

    def test_deps(self):
        seq=rep.sequence(rep.steps(),["grain_change"])
        self.assertEqual(seq,["grain_map","grain_change"])
