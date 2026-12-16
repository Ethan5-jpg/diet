import unittest
import fiber_deltas as d
import numpy as np
import pandas as pd


class ChangeScore(unittest.TestCase):
    def test_no_shared_families(self):
        dev=pd.DataFrame({d.FAM:[1,2]})
        test=pd.DataFrame({d.FAM:[2,2,3,3,4]})
        self.assertEqual(list(d.separated(dev,test)[d.FAM]),[3,3,4])

    def test_delta_learns_only_from_differences(self):
        rng=np.random.default_rng(13)
        n=480
        m=58
        x=rng.normal(size=(n,m))
        delta=rng.normal(size=(n,m))
        c=np.column_stack([np.ones(n),rng.normal(size=n)])
        seen=np.ones_like(x,dtype=bool)
        args=(x,delta,seen,(c,c,c),x[:,2],delta[:,1])
        _,w=d.learn(args,np.arange(n))
        self.assertTrue(np.allclose(w.sum(0),0.))
        self.assertEqual(np.argmax(w[:,0]),2)
        self.assertEqual(np.argmax(w[:,1]),1)
        changed=(x*3,delta,seen,(c,c,c),x[:,3],delta[:,1])
        a,z=d.learn(changed,np.arange(n))
        self.assertTrue(np.allclose(z[:,1:],w[:,1:]))
        ab,p=d.evaluate(c,x[:,2],x@w,x[:,[1,2]],np.arange(n)//2)
        self.assertEqual(p.shape,(3,2))
