import unittest
import fiber_taxa as t
import numpy as np


class SingleTaxon(unittest.TestCase):
    def test_vector_equivalence(self):
        rng=np.random.default_rng(16)
        n=440
        x,cov=rng.normal(size=(2,n))
        c=np.column_stack([np.ones(n),cov])
        g=np.arange(n)//2
        m=rng.normal(size=(n,10))+.3*x[:,None]
        y=rng.normal(size=(n,3))+.4*m[:,:3]
        a,b,pa,p=t.associations(c,x,m,y,g)
        for j in range(m.shape[1]):
            r=t.many(t.orthogonal(c),x,m[:,j],y,g)
            self.assertAlmostEqual(a[j],r["a"])
            self.assertTrue(np.allclose(p[j],r["joint"]))
            self.assertTrue(np.allclose(b[j],r["b"]))
        v,_,pp,_=t.associations(c,x,m,y[:,:0],g)
        self.assertTrue(np.allclose(a,v) and np.allclose(pa,pp))

    def test_joint_requires_concordance(self):
        self.assertEqual(t.agreement(-1.,.02,.1,.01),1.)
        self.assertEqual(t.agreement(-1.,.02,-.1,.03),.03)
