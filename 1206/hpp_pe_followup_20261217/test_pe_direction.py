import unittest
import numpy as np
import pe_direction as dr


def sample(n,seed):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(n,9))
    d=(x[:,2]>0).astype(float)
    x[:,2]=d
    x[::9,5]=np.nan
    g=np.arange(n)//2
    a=np.maximum(0.,2.+x[:,3:4]+rng.normal(size=(n,3)))
    b=np.maximum(0.,a[:,:,None]+rng.normal(size=(n,3,3)))
    b[:,:,0]=b[:,:,1:].mean(2)
    b[::7,2,0]=0.
    return dict(x=x,d=d,a=a,b=b,g=g,days=np.repeat(8,n))


class Direction(unittest.TestCase):
    def test_separation(self):
        train,test=sample(290,1),sample(120,2)
        before=dr.fit(train,test,2,"both",(1,2))
        test["a"]+=4.
        test["b"][:,:,2]+=10.
        after=dr.fit(train,test,2,"both",(1,2))
        self.assertTrue(np.array_equal(before,after))
        v=dr.fit(train,test,2,"both")
        self.assertTrue((v[::7,1]==0.).all())
        self.assertTrue(np.all((v[:,1]>=0)&(v[:,1]<=1)))

    def test_external(self):
        s,t=sample(190,110),sample(166,22)
        scores=dr.assess(s,t)
        self.assertEqual(len(scores),27)
        self.assertEqual(len(dr.assess(s)),27)
        p=dr.transport(s,t,t)
        for j,k in enumerate(dr.NAMES):
            v=t["b"][:,j,0]-t["a"][:,j]
            for label,mask in (("yes",t["d"]==1),("no",t["d"]==0)):
                self.assertAlmostEqual(p[k+".adjusted."+label+".mean"],v[mask].mean())
                self.assertAlmostEqual(p[k+".adjusted."+label+".increase"],(v[mask]>0).mean())
        self.assertAlmostEqual(dr.auc(np.array([False,True,False,True]),[1,4,1,2]),1.)
        self.assertAlmostEqual(dr.auc(np.array([True,False]),[2,2]),.5)
