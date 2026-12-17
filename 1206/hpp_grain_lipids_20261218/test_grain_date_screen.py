import unittest
import numpy as np
from grain_date_screen import mc


class SynchronizedTest(unittest.TestCase):
    def test_merged_maximum(self):
        rng=np.random.default_rng(4823)
        x,y=[rng.normal(size=(18,k)) for k in (20,32)]
        z=lambda matrix:mc.maximum(matrix,1,619,999)[:,1]
        np.testing.assert_allclose(z(np.c_[x,y]),np.maximum(z(x),z(y)))
