import unittest
import numpy as np
import grain_specificity as d


class TestPeers(unittest.TestCase):
    def test_exclude_target(self):
        rng=np.random.default_rng(527)
        vals={k:rng.normal(size=(70,2)) for k in ("pc_1","pc_2","pc_3","fa_1","fa_2")}
        vals["pc_2"][0,0]=np.nan
        x=d.standard(vals)
        n,q=d.reference(x,"pc_1",True)
        self.assertEqual(n,2)
        self.assertTrue(np.isnan(q[0]).all())
        self.assertTrue(np.allclose(q[1:],(x["pc_2"][1:]+x["pc_3"][1:])/2))
        j,r=d.reference(x,"pc_1",False)
        self.assertTrue(np.allclose(r,(x["fa_1"]+x["fa_2"])/2))
