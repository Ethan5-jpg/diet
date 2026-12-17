import unittest
import numpy as np
import grain_pita as f


class TestPita(unittest.TestCase):
    def test_remainder(self):
        x=np.random.default_rng(50).uniform(size=(82,len(f.l.NAMES)+4))
        i=f.l.NAMES.index("flat")+1
        for tag in ("pita","flat","all_pita"):
            w=x[:,i] if tag=="flat" else x[:,i]*.75
            z=f.remaining(x,tag,w)
            self.assertTrue(np.allclose(x.sum(1),z.sum(1)+w))
