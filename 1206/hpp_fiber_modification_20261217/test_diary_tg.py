import unittest
import diary_tg as tg
import pandas as pd
import numpy as np


class Runtime(unittest.TestCase):
    def test_family_blocks(self):
        d=pd.DataFrame({tg.FAM:[0,0,1,2]},index=list("abcd"))
        family=pd.Series([1,2,1,4],index=d.index)
        r=tg.groups(d,["a"],family)
        self.assertEqual(list(r["inside"]),[True,False,False,False])
        self.assertEqual(list(r["outside"]),[False,False,False,True])

    def test_log_changes(self):
        z=pd.DataFrame(dict(later=[1.,4.,6.,1.],stool=[7.,5.,8.,3.]))
        r=tg.target(z,"tg","stool")
        np.testing.assert_allclose(r["follow"]-r["prior"],r["change"])
        self.assertAlmostEqual(r["follow"].std(ddof=1),1.)

    def test_chronology(self):
        t=pd.DataFrame(dict(m_fwd=[0.,1.,np.nan]))
        z=pd.DataFrame(dict(later=[1.,1.,1.],stool=[np.nan,2.,2.]))
        self.assertEqual(list(tg.eligible(t,z,"stool")),[False,True,False])


if __name__=="__main__":
    unittest.main()
