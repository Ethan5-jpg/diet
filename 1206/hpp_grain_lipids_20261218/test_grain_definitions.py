import unittest
import numpy as np
import grain_definitions as z


class TestDefinition(unittest.TestCase):
    def test_equal_vegetables(self):
        rng=np.random.default_rng(111)
        n=301
        x=rng.uniform(size=(n,len(z.l.NAMES)+4))
        y=rng.normal(size=(n,2))
        c=np.ones((n,1))
        h=np.arange(n)
        w=z.compare(c,h,x,x,y)
        p=z.s.estimates(c,h,x,y[:,0],z.l.NAMES)
        self.assertAlmostEqual(w["flat"]["beta"],p["swap"]["flat"]["beta"])
        self.assertAlmostEqual(w["roll"]["r"],1.)
