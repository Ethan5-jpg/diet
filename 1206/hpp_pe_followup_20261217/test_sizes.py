import unittest
from unittest.mock import patch
import numpy as np
import pe_sizes as sizes
import pe_stability as stab


class Effects(unittest.TestCase):
    def test_gaps(self):
        rng=np.random.default_rng(58109)
        n=200
        d=rng.integers(0,2,n)
        x,z,e=rng.normal(size=(3,n))
        y=x-2*x*z*d+.01*e
        r=sizes.effect(np.ones((n,1)),x,d,z,y,np.arange(n),[-1.,2.],.5)
        self.assertAlmostEqual(r["no"]["low"]["beta"],.5,delta=.02)
        self.assertAlmostEqual(r["yes"]["low"]["beta"],1.5,delta=.02)
        self.assertAlmostEqual(r["yes"]["high"]["beta"],-1.5,delta=.02)
        self.assertAlmostEqual(r["spread"]["beta"],-3.,delta=.02)

    def test_robust(self):
        rng=np.random.default_rng(58110)
        a=rng.normal(size=(150,3))
        b=a+rng.normal(size=a.shape)
        b[-1]+=500
        j=np.arange(len(a))
        with patch.object(stab,"DRAWS",19):
            r=stab.analyze(a,b,j>80,j//2)
        self.assertEqual(r["nf"],75)
        self.assertGreater(r["estimate"][2][0][0],5.)
        self.assertLess(abs(r["estimate"][2][2][0]),.5)
        self.assertGreater(r["influence"][0],.85)
