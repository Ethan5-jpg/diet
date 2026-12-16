import unittest
import fiber_resolution as r
import numpy as np


class ResolutionTests(unittest.TestCase):
    def test_nested_labels(self):
        taxa=["f__one|g__a|s__a","f__one|g__a|s__b","f__two|g__a|s__a","f__one|g__b|s__x"]
        x=np.array([[.2,.5,.1,.2],[.1,.3,.3,.3]])
        z,names=r.collapse(x,taxa,"g")
        self.assertEqual(len(names),3)
        self.assertTrue(np.allclose(z[:,names.index("f__one|g__a")],[.7,.4]))
        z,names=r.collapse(x,taxa,"f")
        self.assertEqual(len(names),2)
        self.assertTrue(np.allclose(z.sum(1),1.))
        self.assertEqual(r.prefix(taxa[0],"o"),taxa[0])

    def test_simple_balance(self):
        ab=np.array([[.42,.2,.1,.28],[.1,.2,.42,.28]])
        s=r.simplified(ab,np.array([2,0,1]),np.array([-3.,4.,.2]),1)
        self.assertAlmostEqual(s[0],-s[1])
        self.assertGreater(s[0],1.)
        with self.assertRaises(ValueError):
            r.simplified(ab,np.array([2,0,1]),np.array([3.,4.,.2]),1)
