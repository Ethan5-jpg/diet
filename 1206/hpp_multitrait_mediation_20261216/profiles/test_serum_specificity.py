import unittest
import serum_specificity as p
import numpy as np


class SpecificityTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(617)
        self.n=150
        self.c=np.column_stack([np.ones(self.n),self.rng.normal(size=self.n)])
        self.x=self.rng.normal(size=(self.n,2))
        self.u=self.x+self.rng.normal(size=self.x.shape)
        self.y=self.u[:,0]+.5*self.u[:,1]+self.rng.normal(size=self.n)
        self.g=np.arange(self.n)//2

    def test_parallel(self):
        row=p.fit(self.x,self.x[:,0],self.u,self.y,self.c,self.g)
        for v in row.values():
            self.assertAlmostEqual(v["total"],v["direct"]+v["combined"])
        self.assertAlmostEqual(row["fiber"]["combined"],row["plant"]["combined"])
        a,b=p.zscore(p.clipped(self.x)).T
        z=p.zscore(p.clipped(self.u))
        truth=np.linalg.lstsq(np.column_stack([self.c,b,a,z]),self.y,rcond=None)[0]
        np.testing.assert_allclose(truth[-2:],[v["b"] for v in row["fiber"]["terms"]])
        self.assertTrue(all(0<=v["p"]<=1 for v in row["upf"]["terms"]))

    def test_axes(self):
        z=p.axes(self.x)
        self.assertAlmostEqual(np.corrcoef(z.T)[0,1],0)
        w=p.axes(self.x[:,::-1])
        np.testing.assert_allclose(z,w*[-1,1])
        self.assertAlmostEqual(p.partial(self.c,self.x),p.partial(self.c,self.x+10*self.c))

    def test_collinearity(self):
        with self.assertRaises(ValueError):
            p.axes(self.x[:,[0,0]])
