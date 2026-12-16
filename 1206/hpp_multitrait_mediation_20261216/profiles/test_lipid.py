"""Synthetic regression tests for lipid class grouping and profile ablation."""
from unittest import TestCase
from test_sweep import cohort
import numpy as np
import pandas as pd
import lipid_sets as m


def fixture(n, seed, offset=0):
    d,y = cohort(n, seed)
    d.index = pd.RangeIndex(offset,offset+n)
    r=np.random.default_rng(seed)
    a,b,c=r.normal(size=(3,n))
    y=pd.DataFrame({"lipid:tag_49:2":a, "lipid:tag_48:2":a+.2*r.normal(size=n),
                    "lipid:fa_18":b, "lipid:fa_20":b+.3*r.normal(size=n), "lipid:fa_23":-b,
                    "lipid:pc_1":c, "lipid:pc_2":c+.2*r.normal(size=n)},index=d.index)
    return d,y


class LipidTest(TestCase):
    def test_groups(self):
        d,y=fixture(800,4)
        g=m.sets(y)
        self.assertIn("mean_fa",g)
        self.assertIn(("lipid:fa_18","lipid:fa_20"),g.values())
        self.assertFalse(any(name.startswith("cluster_tag_") for name in g))
        self.assertEqual(g,m.sets(y[y.columns[::-1]]))

    def test_splits_and_leakage(self):
        d,y=fixture(600,6)
        sets=m.partition(list(y),[10,8,1,5,2,7,3])
        self.assertFalse((sets["split1"]&sets["split2"]).any())
        self.assertTrue((sets["split1"]|sets["split2"]).all())
        self.assertListEqual(np.flatnonzero(sets["minus_both"]).tolist(),[5,6])
        self.assertListEqual(np.flatnonzero(~sets["minus_prior"]).tolist(),[0])
        self.assertFalse(sets["minus_top"][0])
        with self.assertRaisesRegex(ValueError,"overlapping"):
            m.ranked_groups(y,y,m.sets(y))

    def test_fit_and_evaluate(self):
        d,y=fixture(600,42)
        v,w=fixture(510,41,2000)
        fits,info=m.train_profiles(d,y)
        self.assertEqual(info["fiber"]["n"],600)
        a,b=m.test_one(v,w,y,m.sets(y),fits)
        self.assertEqual(len(b),120)
        r=m.combine(m.VARIANTS,b,b,True)
        self.assertTrue((r.n_r==510).all())
        self.assertTrue((r.corrected>=r.rep).all())
        self.assertEqual(len(a),12*len(m.sets(y)))

    def test_holdout_invariant(self):
        d,y=fixture(600,62)
        v,w=fixture(480,1,1000)
        g=m.sets(y)
        a=m.ranked_groups(y,w,g)
        w.iloc[:3]=1.e4
        b=m.ranked_groups(y,w,g)
        for key in g:
            np.testing.assert_array_equal(a[key][0][3:],b[key][0][3:])
