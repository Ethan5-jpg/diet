import unittest
import serum_intervention as z
import numpy as np


class InterventionalTests(unittest.TestCase):
    def test_decomposition(self):
        # Orthogonal residuals give an exact test of the four path products.
        n=300
        q=np.linalg.qr(np.column_stack([np.ones(n),np.random.default_rng(884).normal(size=(n,4))]))[0]
        x,ul,um,uy=q[:,1:].T
        l=x*.8+ul
        u=.4*x+.6*l+um
        y=.2*x+.3*l+.7*u+uy
        c=np.ones((n,1))
        w=z.paths(c,x,l,u,y)
        self.assertAlmostEqual(w["prior_alone"],.8*.3)
        self.assertAlmostEqual(w["stool_alone"],.4*.7)
        self.assertAlmostEqual(w["sequential"],.8*.6*.7)
        v=z.randomized(c,x,l,u,y,False)
        self.assertAlmostEqual(v["indirect_high"],(.4+.6*.8)*.7)
        self.assertAlmostEqual(v["indirect_low"],v["indirect_high"])
        self.assertAlmostEqual(v["randomized_total"],w["total"])

    def test_marginal_stool(self):
        n=140
        rng=np.random.default_rng(900)
        c=np.ones((n,1))
        x,l,u=rng.normal(size=(3,n))
        u+=.4*x
        l+=.7*x
        y=x*u+.3*l*u
        w=z.randomized(c,x,l,u,y,True)
        shift=np.linalg.lstsq(np.column_stack([c,x]),u,rcond=None)[0][-1]
        p=np.linalg.lstsq(np.column_stack([c,x]),l,rcond=None)[0]
        self.assertAlmostEqual(w["indirect_high"],shift*(.5+.3*(p[0]+.5*p[1])))
        self.assertAlmostEqual(w["indirect_low"],shift*(-.5+.3*(p[0]-.5*p[1])))
        self.assertAlmostEqual(w["randomized_total"],w["indirect_high"]+w["other_high"])
