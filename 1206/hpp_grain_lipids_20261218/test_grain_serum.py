import unittest
import gbase as g
import gserum as s
import numpy as np
import pandas as pd


class Serum(unittest.TestCase):
    def test_joint_model(self):
        rng=np.random.default_rng(72184)
        n=500
        x=rng.normal(size=n)
        c=np.c_[np.ones(n),rng.normal(size=n)]
        m=np.c_[.35*x,-.18*x]+rng.normal(size=(n,2))
        l=.45*x+rng.normal(size=n)
        h=np.arange(n)//2
        y=.2*x+.5*m[:,0]-.2*m[:,1]+.35*l+.38*x*m[:,0]+.05*rng.normal(size=n)
        ans=s.estimate(c,x,m,h,np.c_[l,y])
        self.assertAlmostEqual(ans["taxa"]["E"]["modify"]["beta"],.38,delta=.01)
        self.assertLess(ans["taxa"]["B"]["a"]["beta"],0.)
        total=ans["direct"]+sum(q["given"] for q in ans["taxa"].values())
        self.assertAlmostEqual(total,ans["total"])
        self.assertGreater(ans["taxa"]["E"]["indirect"]["beta"],0.)
        self.assertAlmostEqual(ans["taxa"]["E"]["indirect"]["p"],max(ans["taxa"]["E"][k]["p"] for k in ("a","b")))

    def test_reports(self):
        t={}
        for k in g.p.co.FOODS:
            main,choice=g.p.co.fields(k)
            t[main]=[0,4,2,2]
            t[choice]=[None]*4
        t["diet_bread_type"]=[None,[1.,3.],[-1.],[4.]]
        t["diet_cereal_type"]=[None,[3.],None,[2.]]
        a=s.reports(pd.DataFrame(t))
        self.assertEqual(a.whole.iloc[0],0.)
        self.assertEqual(a.whole.iloc[1]+a.white.iloc[1],2.)
        self.assertTrue(np.isnan(a.white.iloc[2]))
        self.assertEqual(a.oatmeal.iloc[1],1.)
        self.assertEqual(a.flakes.iloc[3],0.)
        self.assertFalse(s.eligible(np.r_[np.ones(9),np.zeros(80)],True))
