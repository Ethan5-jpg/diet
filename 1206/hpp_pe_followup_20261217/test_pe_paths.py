import pe_core as p
import pe_paths as m
import pe_flank as f
import pe_stats as st
import unittest
import numpy as np


class Mediation(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(7631)
        n=162
        self.g=np.arange(n)//2
        self.d=d=rng.integers(0,2,n).astype(float)
        self.c=c=np.c_[np.ones(n),rng.normal(size=n)]
        self.x=x=rng.normal(size=n)
        self.m=v=rng.normal(size=(n,3))
        v[:,0]+=x*.7+x*d
        self.y=np.c_[rng.normal(size=n),rng.normal(size=n)+v[:,0]*.2+v[:,0]*d*x]

    def test_aggregate(self):
        v=m.phases(self.c,self.d,self.x,self.m,self.y,p.LABELS)
        z=m.paths(self.c,self.d,self.x,self.m,self.y[:,1]-self.y[:,0],p.LABELS)
        for k in z:
            self.assertAlmostEqual(z[k],v["change"][k])
        for k in ("mid","mediated"):
            self.assertAlmostEqual(z["joint.gap."+k],sum(z[t+".gap."+k] for t in p.LABELS))
        self.assertGreater(z["bromii.changed.mediated"],1.)

    def test_replay(self):
        v=m.phases(self.c,self.d,self.x,self.m[:,0],self.y,["T"])
        j=st.phase(self.c,self.x,self.d,self.m[:,0],self.y,self.g)
        for k,u in v.items():
            self.assertAlmostEqual(j[k]["gap"]["beta"],u["T.gap.interaction"])

    def test_times(self):
        v=f.axes(np.abs(self.m))
        z=f.same(self.c,self.d,self.y,self.g,[self.x,self.x+.11*self.m[:,0]],[v,v*2])
        self.assertAlmostEqual(z["change.triad"]["00"]["gap"]["beta"],
                               2*z["change.triad"]["01"]["gap"]["beta"])
