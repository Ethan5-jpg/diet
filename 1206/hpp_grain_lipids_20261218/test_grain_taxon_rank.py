import unittest
import numpy as np
import grain_taxon_rank as q


class TestRanks(unittest.TestCase):
    def test_known_interaction(self):
        rng=np.random.default_rng(86943)
        x=rng.normal(size=160)
        ab=rng.uniform(0,.01,(len(x),40))
        m=q.p.io.dosage(np.log1p(ab[:,:2]/.0001))
        y=np.c_[rng.normal(size=len(x)),m[:,0]*x+rng.normal(size=len(x))*.2]
        rows=q.rank(np.ones((len(x),1)),x,m,ab,[0,1],0,np.arange(len(x))//2,y)
        self.assertEqual(rows["interaction"]["n"],39)
        self.assertEqual(rows["interaction"]["rank"],1)
        self.assertEqual(rows["interaction"]["near_stronger"],0)
