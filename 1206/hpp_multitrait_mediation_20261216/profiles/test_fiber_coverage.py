import unittest
import fiber_coverage as c
import numpy as np


class CoverageTests(unittest.TestCase):
    def test_support_extremes_and_partial(self):
        flag=np.arange(400)<200
        out=c.overlap(flag,flag)
        self.assertEqual(out[0]["effective"],0.)
        balanced=c.overlap(flag,np.arange(400)%2)
        self.assertEqual(balanced[1]["common"],200)
        self.assertAlmostEqual(balanced[1]["effective"],200.)

    def test_weight_influence_and_time_identity(self):
        rng=np.random.default_rng(22)
        n=700
        g=np.arange(n)//2
        x,z=rng.normal(size=(2,n))
        m=.5*x+z+rng.normal(size=n)
        y=z[:,None]+rng.normal(size=(n,3))
        design=np.column_stack([np.ones(n),rng.normal(size=n)])
        units=int(g.max())+3
        left=c.effects(design,x,m,y,g,units)
        right=c.effects(np.column_stack([design,z]),x,m,y,g,units)
        all_d,da,db=c.contrast(left,right)
        self.assertTrue((all_d[0]>.1).all())
        self.assertTrue(np.allclose(all_d[1],da[1]+db[1]))
        self.assertTrue((all_d[1][-2:]==0).all())
        mats=rng.normal(size=(n,3))
        shifted=c.effects(design,x,m,mats,g,units)
        change=c.effects(design,x,m,y-mats,g,units)
        out=c.contrast(left,shifted)[0]
        self.assertTrue(np.allclose(out[0],change[0]*change[1]))
        self.assertTrue(np.allclose(out[1],change[0]*change[3]+change[1]*change[2]))
