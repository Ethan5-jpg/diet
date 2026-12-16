import unittest
import serum_refit as h
import numpy as np


class RefitTests(unittest.TestCase):
    def test_union(self):
        groups=[np.array([1,3,0,3]),np.array([2,0,3])]
        rng=np.random.default_rng(607)
        for k in range(25):
            a,b=h.indices(groups,rng)
            i=np.bincount(a,minlength=4)
            j=np.bincount(b,minlength=3)
            self.assertEqual(i[1],i[3])
            self.assertEqual(i[1],j[2])
            self.assertEqual(i[2],j[1])
            self.assertEqual(i[:3].sum()+j[0],4)

    def test_one_draw(self):
        rng=np.random.default_rng(504)
        n,k=230,51
        g=np.arange(k)//2
        v=rng.normal(size=(n,5))
        survey=v,v[:,0]+rng.normal(size=n),rng.normal(size=(k,5))
        a=rng.uniform(.0001,1.,size=(n+k,22))
        a=a/a.sum(1,keepdims=True)
        c=np.column_stack([np.ones(n),rng.normal(size=n)])
        data=(np.log(a+h.EPS).T,np.ones((22,n),dtype=np.float32),c,survey[1][:,None])
        raw=rng.normal(size=(n,6))
        raw[:,0]=2.
        test=rng.normal(size=(2*k,6))
        mask=np.ones(n,dtype=bool)
        serum=raw,test,mask,c
        groups=[np.arange(n)]*2
        t=groups,survey,data,np.arange(n)%5,serum,g,np.ones((k,1)),np.zeros((k,4))
        d,p=h.one(t,15)
        self.assertEqual(p,1)
        self.assertIn("training_change",d)
        self.assertAlmostEqual(d["change"],d["follow"]-d["prior"])
        self.assertEqual(d,h.one(t,15)[0])
