import unittest
import pe_specificity as f
import numpy as np


class MarkerComparison(unittest.TestCase):
    def test_panels(self):
        rng=np.random.default_rng(7072)
        n=128
        x=rng.normal(size=n)
        d=np.tile([0.,1.],n//2)
        a=rng.gamma(1,1,size=(n,41))*rng.binomial(1,.6,size=(n,41))
        a/=a.sum(1,keepdims=True)
        ids=[10,5,3]
        eligible,triads,parts,info=f.alternatives(a,d,ids,4)
        self.assertTrue(all(len(set(v))==3 and not set(v)&set(ids) for v in triads))
        self.assertEqual(len(set(triads)),len(triads))
        for items in parts:
            self.assertTrue(all(len(set(v)&set(ids))==2 for v in items))
        z=f.p.io.dosage(np.log1p(a[:,ids].sum(1)/.0001))
        y=-x*d*z+.02*rng.normal(size=n)
        result,tests,scores=f.benchmark(np.ones((n,1)),x,d,y,np.arange(n)//2,a,ids,
                                       eligible,triads,parts)
        self.assertEqual(result["rank"]["triad"]["t"],1)
        self.assertEqual(result["replace"]["all"]["extreme_t"],0)
        self.assertEqual(len(tests),len(eligible)+1)
        self.assertEqual(len(tests),len(scores))
