import unittest
import numpy as np
import grain_precision as t


class TestPrecision(unittest.TestCase):
    def test_maximum(self):
        z=np.random.default_rng(918).normal(size=(12,8))
        m=t.maximum(z,3,700,499)
        self.assertTrue((m[:,1]>=m[:,0]).all())
        self.assertTrue(np.allclose(t.maximum(z[:,:3],3,700,499)[:,1],m[:,0],rtol=0,atol=1.e-12))
        self.assertEqual(t.limits(0,31)[0],0.)
        self.assertEqual(t.limits(31,31)[1],1.)
