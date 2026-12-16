import unittest
import fiber_constraints as s
import numpy as np


class ConstrainedTests(unittest.TestCase):
    def test_joint_algebra(self):
        n=410
        rng=np.random.default_rng(68)
        v=rng.normal(size=(n,5))
        v[:,1:]+=v[:,[0]]*.5
        y=rng.normal(size=(n,4))+v[:,1:]
        c=np.column_stack([np.ones(n),rng.normal(size=n)])
        ab,a,b=s.regression(c,v,y)
        self.assertTrue(np.allclose(ab,a[:,None]*b))
        for j in range(4):
            w=s.many(s.orthogonal(c),v[:,0],v[:,j+1],y,np.arange(n)//2)
            self.assertTrue(np.allclose(w["ab"],ab[j]))

    def test_conditional_correlations(self):
        rng=np.random.default_rng(15)
        x=rng.normal(size=(400,3))
        y=rng.normal(size=(400,2))
        c=np.column_stack([np.ones(len(x)),rng.normal(size=len(x))])
        ref=s.partial(c,x,y)
        shifted=s.partial(c,x+c[:,[1]]*100,y+c[:,[1]]*10)
        self.assertTrue(np.allclose(ref,shifted))
