import unittest
import grain_flake_detail as m
import pandas as pd
import numpy as np


class DescriptorTest(unittest.TestCase):
    def test_components(self):
        v=pd.Series(["branflakes","corn flakes","maize meal","fiber one","wheat flakes",
                     "chocolate","grain","bran corn flakes"])
        self.assertEqual(list(m.classify(v)),[*m.PARTS,"bran"])

    def test_reconciles(self):
        rng=np.random.default_rng(13)
        x=rng.integers(2,size=(300,4)).astype(float)
        x[:280,1:3]=0
        w=pd.DataFrame(x,columns=["a","b","c","d"])
        y=rng.normal(size=(300,2))
        v=m.evaluate(np.ones((300,1)),np.arange(300)//2,rng.integers(2,size=300),w,
                     rng.normal(size=(300,3)),y)
        self.assertEqual(len(v["parts"]),2)
        self.assertAlmostEqual(v["report"]["B"]["difference"],
                               sum(z["B"]["component"] for z in v["parts"].values()))
