import unittest
import numpy as np
import grain_three_panel as t


class TestPartition(unittest.TestCase):
    def test_family_order(self):
        rng=np.random.default_rng(91)
        g=rng.integers(0,130,size=401)
        i=t.split(g)
        order=rng.permutation(len(g))
        self.assertTrue(np.array_equal(t.split(g[order]),i[order]))
        self.assertEqual(len(set(g[i])&set(g[~i])),0)
        self.assertLessEqual(abs(len(set(g[i]))-len(set(g[~i]))),1)
