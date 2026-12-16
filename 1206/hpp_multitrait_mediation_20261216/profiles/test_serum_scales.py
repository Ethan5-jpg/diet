import unittest
import serum_scales as h
import numpy as np
import pandas as pd


class ScaleTests(unittest.TestCase):
    def test_endpoints(self):
        rng=np.random.default_rng(221)
        labels=[str(i)+":"+str(j) for i in (47,48,51,52) for j in (2,3,4)]
        labels=[k for k in labels if k not in h.ft.PRIOR]
        cols=["lipid:tag_"+k for k in labels+sorted(h.ft.PRIOR)]
        tr=pd.DataFrame(rng.random((70,len(cols))),columns=cols)
        w=tr.iloc[:20].copy()
        y=w.copy()
        y.iloc[0,1]=np.nan
        y.iloc[1,-1]=0.
        for k in h.METHODS:
            z=h.trends(tr,[w,y],labels,k)
            self.assertEqual(z["carbon"].shape,(20,2))
            self.assertAlmostEqual(z["carbon"][0,0],z["carbon"][0,1])
            self.assertTrue(np.isfinite(z[sorted(h.ft.PRIOR)[-1]][1,1]))

    def test_pair_masks(self):
        cols=["v"+str(j) for j in range(16)]
        tr=pd.DataFrame(np.ones((30,16)),columns=cols)
        w=tr.iloc[:5].copy()
        y=w.copy()
        y.iloc[0,1]=np.nan
        spec=cols,np.array([[-2]*16,[2]*16,[0]*16,[1]*16]),np.ones(16),30
        r,n=h.support([w,y],spec,tr)
        self.assertEqual(n,16)
        self.assertEqual(r["common"][0].tolist(),[15,15])
        self.assertTrue(np.isnan(r["complete99"][0]).all())
        self.assertEqual(r["detection"][0].tolist(),[1.,15/16])

    def test_no_dense_panel(self):
        v=pd.DataFrame(np.ones((30,13)))
        v.iloc[0,:]=np.nan
        v.iloc[1,4:]=np.nan
        spec=list(v),np.array([[-2]*13,[2]*13,[0]*13,[1]*13]),np.ones(13),20
        r,n=h.support([v,v],spec,v)
        self.assertEqual(n,4)
        self.assertTrue(np.isnan(r["complete99"]).all())
        self.assertEqual(np.isfinite(r["common"]).sum(),56)
