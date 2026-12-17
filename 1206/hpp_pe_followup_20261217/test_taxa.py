import unittest
import pe_core as p
import pe_taxa as m
import pe_stats as st
import numpy as np


class Components(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(856)
        n=150
        self.ab=rng.dirichlet(np.ones(16),n)
        self.taxa=self.ab[:,:3]
        self.c=np.c_[np.ones(n),rng.normal(size=n)]
        self.x=rng.normal(size=n)
        self.d=rng.binomial(1,.48,n).astype(float)
        self.g=np.arange(n)//2
        self.y=rng.normal(size=n)
        self.z=m.axis(self.ab,self.taxa)["triad"]

    def test_agreement(self):
        c,x,d,z,y,g=self.c,self.x,self.d,self.z,self.y,self.g
        old=p.lp.moderation(c,x,z,y,g,d)
        new,u,s=st.single(c,x,d,z,y,g)
        for k in ("beta","se","p"):
            self.assertAlmostEqual(new["gap"][k],old["gap"][k])
        st.signs([new["gap"]],[s],499)
        self.assertEqual(new["gap"]["sign"],new["gap"]["maxp"])

    def test_joint_coefficients(self):
        c,x,d,g=self.c,self.x,self.d,self.g
        v=p.io.dosage(np.log(self.taxa+.0001))
        y=self.y+v[:,1]*x*d*4.
        a,_,_=st.moderation(c,x,d,v,y,g,p.LABELS)
        self.assertAlmostEqual(a["adolescentis"]["gap"]["beta"],4.,delta=.65)
        self.assertLess(a["joint"]["p"],.0001)
        b,_,_=st.moderation(c,x,1.-d,v,y,g,p.LABELS)
        for k in p.LABELS:
            self.assertAlmostEqual(a[k]["changed"]["beta"],b[k]["stable"]["beta"])
            self.assertAlmostEqual(a[k]["gap"]["beta"],-b[k]["gap"]["beta"])

    def test_exclusion(self):
        small=self.taxa.copy()
        small[:,0]=0.
        original=m.axis(self.ab,self.taxa)
        self.assertTrue(np.allclose(original["omit_bromii"],p.io.dosage(np.log1p(small.sum(1)*1.e4))))
        self.assertTrue(np.isfinite(m.balances(small)).all())
