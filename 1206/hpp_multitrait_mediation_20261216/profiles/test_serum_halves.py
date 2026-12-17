import unittest
import serum_halves as p
import numpy as np


class SplitConsistency(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(237)
        self.z=rng.normal(size=(156,2))
        self.c=np.column_stack([np.ones(156),rng.normal(size=156)])
        self.z[:,1]+=self.z[:,0]
        self.lv=rng.normal(size=(156,2))
        self.lv[:,0]+=self.z[:,1]
        self.lv[:,1]+=.7*self.lv[:,0]
        self.y=self.lv[:,:,None]+.45*rng.normal(size=(156,2,2))

    def test_half_exchange(self):
        a=p.metrics(self.c,self.z,self.y)
        b=p.metrics(self.c,self.z,self.y[:,:,::-1])
        for k in a:
            self.assertAlmostEqual(a[k],b[k])
        self.assertIn("cross_shift",a)

    def test_cross_products(self):
        x,u=p.zscore(p.clipped(self.z)).T
        c=np.column_stack([self.c,x,u])
        a,b,d,e=p.b.residual(c,self.y.reshape(-1,4)).T
        score=p.metrics(self.c,self.z,self.y)
        self.assertAlmostEqual(score["initial"],4*(a@b)/((a+b)@(a+b)))
        self.assertAlmostEqual(score["cross_persistence"],(a@e+b@d)/(2*(a@b)))
        self.assertAlmostEqual(score["cross_shift"],score["follow"]-score["prior"]*score["cross_persistence"])

    def test_switch(self):
        names=["lipid:tag_49:2","lipid:tag_50:2","lipid:fa_1","lipid:fa_2","lipid:pc_1","lipid:pc_2"]
        masks=list(p.allocations(names,np.arange(6.)+1,20))
        self.assertEqual(len(masks),21)
        for a in masks:
            self.assertTrue((a[::2]!=a[1::2]).all())
        y=np.repeat(self.y,3,axis=2)/3
        out=p.study(self.c,self.z,y,np.arange(len(y)),masks,35)
        self.assertEqual(out["boot"]["initial"]["valid"],35)
        self.assertEqual(out["partitions"]["follow"]["valid"],20)

    def test_invalid(self):
        out=p.summarize({"initial":-.11},[{"initial":-.12}])
        self.assertIsNone(out["cross_shift"]["value"])
        self.assertEqual(out["independent_shift"]["valid"],0)


if __name__=="__main__":
    unittest.main()
