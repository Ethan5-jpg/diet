import unittest
from unittest.mock import patch
import numpy as np
import pe_panel_cv as f


class HeldOut(unittest.TestCase):
    def test_parallel_and_baseline(self):
        rng=np.random.default_rng(9251)
        n=152
        a=rng.lognormal(-5,1.1,(n,3))
        x=rng.normal(size=n)
        d=(rng.random(n)>.5).astype(float)
        g=np.arange(n)//2
        c=np.c_[np.ones(n),rng.normal(size=(n,2))]
        z=f.markers(a)
        y=x*d*(z[:,6]-z[:,6].mean())+rng.normal(size=n)*.1
        np.testing.assert_allclose(z[:,6],np.log1p(a.sum(1)/.0001))
        with patch.object(f.gen.sc,"SEEDS",f.gen.sc.SEEDS[:2]):
            tables,winners=f.losses(c,x,d,z,g,y)
        self.assertEqual(sum(winners.values()),2*f.gen.cv.FOLDS)
        for table in tables.values():
            result=f.report(table,g)
            self.assertEqual(len(result["rows"]),27)
            self.assertAlmostEqual(result["rows"]["T.gain"]["beta"],
                                   f.gen.ps.summary(table["T"],g)["gain"]["pct"])
