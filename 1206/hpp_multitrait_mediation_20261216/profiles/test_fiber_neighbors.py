import unittest
import fiber_neighbors as n
import numpy as np
import pandas as pd


class Neighbors(unittest.TestCase):
    def test_center_and_neighbor(self):
        a=["45:2","46:2","47:2","48:2","44:2","47:0"]
        self.assertEqual(n.triples(a,True),[["44:2","45:2","46:2"],["46:2","47:2","48:2"]])
        self.assertEqual(n.triples(a,False),[["45:2","46:2","47:2"]])
        with self.assertRaises(ValueError):
            n.triples(a+["49:2"],True)

    def test_invariant_to_intensity_and_linear_chain_effect(self):
        rng=np.random.default_rng(345)
        cols=[str(k)+":3" for k in range(42,49)]
        ref=pd.Series(np.arange(80)<50)
        a=pd.DataFrame(np.exp(rng.normal(size=(80,len(cols)))),columns=cols)
        z=n.contrasts(a,ref,cols,n.triples(cols,True))
        v=a*np.exp(rng.normal(size=(80,2))@np.vstack([np.ones(7),np.arange(7)]))
        w=n.contrasts(v,ref,cols,n.triples(cols,True))
        self.assertTrue(np.allclose(z[:,:,0],w[:,:,0]))

    def test_minimum(self):
        a=np.ones((20,7,2))
        a[0,:2,0]=np.nan
        a[1,5,0]=np.nan
        v,f=n.average(a)
        self.assertTrue(np.isnan(v[0,0]))
        self.assertEqual(v[1,0],1)
        self.assertAlmostEqual(f[0,0],5/7)
