import unittest
import serum_diaries as f
import numpy as np
import pandas as pd


class TransportTests(unittest.TestCase):
    def test_calibration(self):
        rng=np.random.default_rng(730)
        n=800
        c=np.column_stack([np.ones(n),rng.normal(size=n)])
        w=rng.normal(size=n)
        m=.4*w+rng.normal(size=n)
        x=.73*w+.42*m+c[:,1]
        y=.9*m-.3*x+c[:,1]
        a=f.source(c,np.column_stack([x,w,m]))
        r=f.target(c,np.column_stack([w,m,y]),a)
        self.assertAlmostEqual(r["direct"],-.3)
        self.assertAlmostEqual(r["b_obs"],.9-.3*.42)
        self.assertAlmostEqual(r["b"],.9)
        self.assertAlmostEqual(r["ab"],.9*r["a"])

    def test_guard(self):
        x=pd.DataFrame({f.FAM:[1,2]})
        with self.assertRaises(ValueError):
            f.arrays(x,x.copy())
        rng=np.random.default_rng(45)
        v=rng.normal(size=(200,3))
        v[:,0]=-v[:,1]
        with self.assertRaises(ValueError):
            f.source(np.ones((len(v),1)),v)

    def test_mediator_units(self):
        rng=np.random.default_rng(306)
        n=550
        c=np.ones((n,1))
        v=rng.normal(size=(n,3))
        v[:,0]+=v[:,1]
        u=v[:,1:].copy()
        y=rng.normal(size=(n,2))
        prior=rng.normal(size=n)
        base=f.estimate([c,v,prior],[c,u,y])
        u[:,1]*=4.
        v[:,2]*=4.
        rep=f.estimate([c,v,prior],[c,u,y])
        for k in f.m.TESTS:
            self.assertAlmostEqual(base[k+".ab"],rep[k+".ab"])
            self.assertAlmostEqual(base[k+".a"]*4,rep[k+".a"])
