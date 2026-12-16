import unittest
import fiber_waist as w
import numpy as np


class Ratios(unittest.TestCase):
    def test_component_and_change(self):
        rng=np.random.default_rng(44)
        n=650
        x=rng.normal(size=n)
        m=.4*x+rng.normal(size=n)
        c=np.column_stack([np.ones(n),rng.normal(size=n)])
        z=rng.normal(size=(2,n,4))
        z[1,:,1]-=.8*m
        raw=np.exp(.1*z)
        y,sc=w.transform(raw)
        v=w.estimate(c,x,m,y,np.arange(n)//2,sc,1.)["change"]
        self.assertGreater(v["waist_hip"]["ab"],.08)
        self.assertAlmostEqual(v["waist_height"]["log_per5"],
             v["waist"]["log_per5"]-v["height"]["log_per5"])
        y2,_=w.transform(raw*np.array([50.,20.,100.,20.]))
        self.assertTrue(np.allclose(y,y2))

    def test_nonpositive(self):
        with self.assertRaises(ValueError):
            w.transform(np.zeros((2,10,4)))
