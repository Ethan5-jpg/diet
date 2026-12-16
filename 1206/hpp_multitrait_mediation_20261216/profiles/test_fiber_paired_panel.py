import unittest
import fiber_paired_panel as p
import numpy as np


class PairedPanelTests(unittest.TestCase):
    def test_partitions(self):
        g=np.arange(300)//2
        roles=np.array(["a","b","c"])[g%3]
        part=p.folds(g,roles,np.random.default_rng(174))
        self.assertTrue((part[::2]==part[1::2]).all())
        self.assertTrue((np.bincount(part)==60).all())
        roles[0]="b"
        with self.assertRaises(ValueError):
            p.folds(g,roles,np.random.default_rng(174))

    def test_increment_reference(self):
        rng=np.random.default_rng(679)
        y=rng.normal(size=(170,2))
        x=np.zeros((3,170,len(p.MODELS),2))
        x[:,:,list(p.MODELS).index("prior")]=.8*y
        x[:,:,list(p.MODELS).index("prior_gut")]=y
        z=p.scores(y,x)["log_ratio"]
        self.assertEqual(z["prior_gut"]["r2"],100.)
        self.assertAlmostEqual(z["prior_gut"]["gain"],100.-z["prior"]["r2"])
        self.assertEqual(z["gut"]["gain"],0.)
        x[1,1,1,1]=np.nan
        with self.assertRaises(ValueError):
            p.scores(y,x)

    def test_change(self):
        rng=np.random.default_rng(774)
        n=400
        x=rng.normal(size=n)
        g=np.arange(n)//2
        m=x+rng.normal(size=n)
        y=m+rng.normal(size=n)
        delta=rng.normal(size=n)
        test=p.association(np.ones((n,1)),x,m,np.column_stack([y,y+delta,delta]),g,["a","b","c"])
        self.assertAlmostEqual(test["b"]["ab"]-test["a"]["ab"],test["c"]["ab"])
