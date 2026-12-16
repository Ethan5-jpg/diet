import unittest
import fiber_joint_refit as j
import numpy as np


class RefitTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(506)
        self.n=420

    def test_scale_and_evaluation_isolation(self):
        r,n=self.rng,self.n
        data=[(r.normal(size=(n,k)),r.normal(size=(50,k))) for k in (12,14)]
        train=np.arange(n)
        valid=train%4!=1
        adj=np.column_stack([np.ones(n),r.normal(size=(n,3))])
        args=(train,valid,adj,r.normal(size=n),r.normal(size=n))
        z=j.recalibrate(data,*args)
        self.assertEqual(z.shape,(50,2))
        constant=[(x.copy(),y.copy()) for x,y in data]
        constant[0][0][:,0]=0.
        flags=[]
        pred=j.recalibrate(constant,*args,constants=flags)
        self.assertEqual(flags,[1,0])
        self.assertTrue(np.isfinite(pred).all())
        alt=[(3*x+2,3*y+2) for x,y in data]
        alt[0][1][0]=1.e5
        v=j.recalibrate(alt,*args)
        self.assertTrue(np.allclose(v[1:],z[1:]))
        self.assertTrue(np.allclose(v[:,1],z[:,1]))

    def test_fold_replay(self):
        r,n=self.rng,self.n
        t=r.normal(size=(16,n+20))
        obs=np.ones((16,n),np.float32)
        c=np.column_stack([np.ones(n),r.normal(size=n)])
        x=r.normal(size=(n,2))
        fold=np.arange(n)%5
        ids=np.arange(n)
        score,final=j.project((t,obs,c,x),fold,ids,20)
        x[fold==3,0]+=10
        other,pred=j.project((t,obs,c,x),fold,ids,20)
        self.assertTrue(np.allclose(score[fold==3],other[fold==3]))
        self.assertFalse(np.allclose(pred,final))
        self.assertEqual(pred.shape,(20,))

    def test_slope_and_stability(self):
        r,n=self.rng,self.n
        x=r.normal(size=n)
        m=1.4*x+r.normal(size=n)
        a=j.estimate(np.ones((n,1)),np.column_stack([x,m,x-2*m,m]))
        self.assertAlmostEqual(a[0],-2*a[1])
        q=j.summary({"a":.1},np.array([[-1.],[0.],[1.],[2.]]))
        self.assertEqual(q["a"]["positive"],2)
        self.assertEqual(q["a"]["quantiles"][1],.5)
