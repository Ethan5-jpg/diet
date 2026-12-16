from itertools import permutations
from unittest import TestCase
import numpy as np
import attenuation as a


class Changes(TestCase):
    def setUp(self):
        rng=np.random.default_rng(1187)
        self.c=np.column_stack([np.ones(350),rng.normal(size=(350,3))])
        self.more=rng.normal(size=(350,6))
        w=rng.normal(size=(350,6))
        w[:,1]+=.4*w[:,0]+self.more[:,0]
        w[:,2:]+=w[:,1:2]-.5*self.more[:,1:2]
        self.v=a.zscore(w)
        self.g=np.arange(350)//2

    def test_weight_derivative(self):
        # Refit directly in unequal row weights, recomputing all SD ratios.
        c=self.c
        v=self.v
        p,u=a.associations(a.orthogonal(c),v)
        def ref(w):
            x,m,y=v[:,0],v[:,1],v[:,2:]
            z=np.sqrt(w[:,None])
            sd=np.sqrt(np.average((v-np.average(v,weights=w,axis=0))**2,weights=w,axis=0))
            first=np.linalg.lstsq(z*np.column_stack([c,x]),z[:,0]*m,rcond=None)[0][-1]*sd[0]/sd[1]
            b=np.linalg.lstsq(z*np.column_stack([c,x,m]),z*y,rcond=None)[0][-1]*sd[1]/sd[2:]
            return np.stack([np.full(len(b),first),b,first*b])
        w=np.ones(len(v))
        np.testing.assert_allclose(p,ref(w))
        for i in [1,4,120]:
            j=np.zeros(len(w))
            j[i]=1.e-4
            np.testing.assert_allclose((ref(w+j)-ref(w-j))/(2.e-4),u[:,i],atol=1.e-9)

    def test_factorial_against_all_orders(self):
        blocks=np.array_split(self.more,5,axis=1)
        s,u,cube=a.factorial(self.c,blocks,self.v,self.g)
        result=np.zeros_like(s[5:])
        for order in permutations(range(5)):
            k=0
            for j in order:
                next_k=k|(1<<j)
                result[j]+=(cube[k,2]-cube[next_k,2])/120
                k=next_k
        np.testing.assert_allclose(result,s[5:],atol=1.e-10)
        np.testing.assert_allclose(s[0]-s[1],s[5:].sum(0))
        np.testing.assert_allclose(s[0]-s[1],s[3]+s[4])
        self.assertEqual(u.shape,(350,40))
        self.assertTrue(np.max(abs(u.sum(0)))<1.e-9)

    def test_shared_cluster_draws(self):
        x=self.more-self.more.mean(0)
        v,c=a.intervals(x,7,999)
        w,d=a.intervals(np.column_stack([x,x]),7,999)
        np.testing.assert_allclose(v,w[:len(v)])
        self.assertAlmostEqual(c,d)

    def test_constant_block(self):
        blocks=[self.more,np.zeros((350,2))]
        s,_,_=a.factorial(self.c,blocks,self.v,self.g)
        np.testing.assert_allclose(s[-1],0.,atol=1.e-10)
