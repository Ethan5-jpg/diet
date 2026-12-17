import unittest
import pe_retro as rr
from test_pe_direction import sample
import numpy as np


class Retrospective(unittest.TestCase):
    def test_two_coefficients(self):
        rng=np.random.default_rng(777)
        v=rng.normal(size=(200,5))
        c=np.c_[np.ones(len(v)),v[:,0]]
        x=v[:,1:3]
        d=(v[:,3]>0).astype(float)
        z=v[:,4]
        beta=np.array([-.2,.8])
        y=3+x[:,1]*z+z*d+x[:,0]*d+(x@beta)*d*z
        b,info=rr.fit(c,d,z,x,y,True)
        self.assertTrue(np.allclose(beta,b))
        self.assertGreaterEqual(info["vif"],1.)
        r=np.array([[.5,-1.],[.5,1.]])
        a,_=rr.fit(c,d,z,x@r,y)
        self.assertTrue(np.allclose(r@a,beta))

    def test_no_pe_or_target_early(self):
        rng=np.random.default_rng(301)
        s,t=sample(392,84),sample(138,102)
        del t["a"]
        y={k:rng.normal(size=(138,2)) for k in rr.TRAITS}
        args=s,t,np.c_[np.ones(138),rng.normal(size=138)],rng.normal(size=138),y
        meta={}
        b=rr.evaluate(args,meta=meta)
        self.assertEqual(len(meta),24)
        self.assertEqual(len(b),48)
        self.assertEqual(set(b),set(rr.evaluate(args,rng=rng)))
