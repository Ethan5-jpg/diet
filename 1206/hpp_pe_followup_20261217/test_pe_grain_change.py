import unittest
import numpy as np
import pe_grain_change as f


class Opposite(unittest.TestCase):
    def test_changes(self):
        x=np.full((5,3),4.)
        y=x+np.c_[[-1,1,2,0,-3],[2,-2,1,-1,-1],np.zeros(5)]
        a=f.shifts(x,y)
        np.testing.assert_allclose(a["tilt"],[1.5,-1.5,-.5,-.5,1])
        np.testing.assert_allclose(a["opposite"],[1,-1,0,0,0])
        for key,v in f.shifts(y,x).items():
            np.testing.assert_allclose(v,-a[key])

    def test_group(self):
        rng=np.random.default_rng(1467044)
        n=304
        g=np.arange(n)//2
        c=np.c_[np.ones(n),rng.normal(size=n)]
        d=rng.integers(0,2,n).astype(float)
        x,y=rng.gamma(2,2,size=(2,n,3))
        a=f.change(c,d,g,x,y)
        self.assertIn("more_grain0",a)
        self.assertEqual(len(f.change(c,d,g,x,y,False)),5)
        np.testing.assert_allclose(a["tilt"]["means"],
            (np.array(a["grain"]["means"])-a["veg"]["means"])/2)
