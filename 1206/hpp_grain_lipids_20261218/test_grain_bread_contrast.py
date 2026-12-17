import unittest
import numpy as np
import grain_bread_contrast as a


class TestBread(unittest.TestCase):
    def test_swap(self):
        n=164
        g=np.arange(n)
        rng=np.random.default_rng(29)
        x=rng.normal(size=(n,2))
        m=rng.normal(size=(n,2))
        y=rng.normal(size=(n,2))
        y[:,1]=m[:,1]*(x[:,0]-x[:,1])+.1*y[:,1]
        r=[]
        for q in (x,x[:,::-1]):
            v=a.model(np.ones((n,1)),g,q,m,y,"paired",np.ones(n,bool),False)
            r.append(v["rows"]["B"]["diff"])
        self.assertAlmostEqual(r[0]["beta"],-r[1]["beta"])
        self.assertLess(r[0]["p"],1.e-5)
