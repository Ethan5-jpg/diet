import unittest
import serum_legacy as h
import numpy as np


class LegacyTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(633)
        self.v=rng.normal(size=(126,4))
        self.c=np.column_stack([np.ones(len(self.v)),rng.normal(size=len(self.v))])
        self.g=np.arange(len(self.v))//2

    def test_identical_projections(self):
        w=self.v.copy()
        w[:,1:]=w[:,1:]*3+1.
        row=h.compare(self.c,self.v,w)
        for k in h.m.TESTS:
            self.assertAlmostEqual(row["difference_"+k],0.)
        a=h.boot(self.c,self.v,self.v,self.g,50)
        for k in h.m.TESTS:
            np.testing.assert_allclose(a["difference_"+k]["limits"],0.)

    def test_paired_differences(self):
        w=self.v.copy()
        w[:,3]+=w[:,1]
        a=h.compare(self.c,self.v,w)
        b=h.compare(self.c,w,self.v)
        for k in h.m.TESTS:
            self.assertAlmostEqual(a[k]-b[k],a["difference_"+k])
