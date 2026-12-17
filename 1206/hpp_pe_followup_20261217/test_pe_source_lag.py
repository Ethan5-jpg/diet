import unittest
import numpy as np
import pandas as pd
import pe_source_lag as f


class SourceTest(unittest.TestCase):
    def test_partition(self):
        cols=["fiber_"+k for k in [*f.src.GROUPS,"remaining"]]
        mat=pd.DataFrame(np.ones((7,len(cols))),columns=cols)
        x=f.components(mat,mat.sum(1))
        np.testing.assert_allclose(x[0],[1,1,2,3,3])
        np.testing.assert_allclose(f.expand(x,False)[0],[1,9])

    def test_substitution(self):
        rng=np.random.default_rng(2381)
        n=300
        g=np.arange(n)//2
        c=np.c_[np.ones(n),rng.normal(size=n)]
        a,b,m=[rng.normal(size=(n,5)) for _ in range(3)]
        y=m[:,:3]+rng.normal(size=(n,3))
        y[:,1]=3*b[:,0]-b[:,1:].sum(1)+a[:,0]+m[:,1]
        res=f.slopes(c,g,b,y,a,m)
        self.assertEqual(len(res),9)
        self.assertAlmostEqual(res["adolescentis.veg_minus_other"]["beta"],4/y[:,1].std(ddof=1),delta=.05)
        for clip in (True,False):
            self.assertEqual(len(f.slopes(c,g,b-a,y,cap=clip,detail=True)),15)
