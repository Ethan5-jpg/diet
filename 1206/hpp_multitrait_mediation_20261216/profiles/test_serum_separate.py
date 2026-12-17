import unittest
import serum_separate as p
import numpy as np


class SeparateLearning(unittest.TestCase):
    def test_roles(self):
        g=np.repeat(np.arange(51),2)
        q=g[10:]
        seen=np.zeros((3,len(g)),int)
        runs=list(p.splits((q,g),1))
        self.assertEqual(len(runs),6)
        for ix,im,iy in runs:
            self.assertFalse(set(q[ix])&set(g[im]))
            self.assertFalse(set(q[ix])&set(g[iy]))
            self.assertFalse(set(g[im])&set(g[iy]))
            seen[0,ix+10]+=1
            seen[1,im]+=1
            seen[2,iy]+=1
        self.assertTrue((seen[:,10:]==2).all())
        self.assertTrue((seen[1:,:10]==2).all())

    def test_untouched_targets(self):
        rng=np.random.default_rng(919)
        n=600
        t=86
        g=np.arange(n)
        ids=next(p.splits((g,g),1))
        iq,im,iy=ids
        design=np.column_stack([np.ones(n),rng.normal(size=(n,3))])
        survey=rng.normal(size=(n,5)),rng.normal(size=n),rng.normal(size=(t,5))
        train=rng.normal(size=(17,n+t)),np.ones((17,n)),design,rng.normal(size=(n,1))
        serum=rng.normal(size=(n,25)),rng.normal(size=(2*t,25)),np.ones(n,bool),design
        items=(g,g),survey,train,np.zeros(n),serum,np.arange(t),None,None
        z,info=p.train_once(items,ids)
        self.assertEqual(z.shape,(t,4))
        self.assertEqual(info["ny"],n//3)
        survey[1][np.r_[im,iy]]=1.e4
        train[-1][iq]=1.e4
        serum[0][np.r_[im,iq]]=1.e4
        z1,_=p.train_once(items,ids)
        np.testing.assert_allclose(z,z1)
        self.assertTrue(all(r>.999999 for r in p.agreement(z,z1).values()))

    def test_allocation_summaries(self):
        a=p.dispersion([{"x":-3},{"x":1.},{"x":0}])
        self.assertEqual(a["x"]["positive"],1)
        self.assertEqual(a["x"]["first"],-3)
        self.assertEqual(a["x"]["range"][2],0.)
        with self.assertRaises(ValueError):
            p.dispersion([{"a":0.},{"b":1.}])

    def test_stability(self):
        rng=np.random.default_rng(888)
        v=rng.normal(size=(100,4))
        c=np.ones((100,1))
        meta=p.values(v,{"ref":c})
        boot=p.boot(c,v,np.repeat(np.arange(50),2),40)
        for k in p.TARGETS:
            self.assertEqual(meta["ref."+k],boot[k]["value"])


if __name__=="__main__":
    unittest.main()
