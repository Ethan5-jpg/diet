import unittest
import serum_overlap_refit as p
import numpy as np


class OverlapResampling(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(480)
        self.t=rng.normal(size=(100,4))
        self.v=rng.normal(size=(313,3))
        self.c={"scheduled":np.column_stack([np.ones(len(self.t)),rng.normal(size=len(self.t))])}
        self.z=rng.normal(size=(100,5))
        self.a=rng.normal(size=(313,5))
        self.z[:,0]+=1.

    def test_order(self):
        test=np.arange(20).reshape(10,2)
        comp=np.arange(14).reshape(7,2)
        w=p.append_assays(test,comp)
        a,b=np.split(w,2)
        np.testing.assert_array_equal(a[5:],comp)
        np.testing.assert_array_equal(b[5:],comp)
        np.testing.assert_array_equal(np.vstack([a[:5],b[:5]]),test)

    def test_frozen(self):
        row=p.evaluate(self.t,self.v,self.c,self.z,self.a)
        ref=p.b.effects(self.c["scheduled"],self.t)
        for name,term in zip(("follow","both","outcome"),("follow","conditioned","outcome_adjusted")):
            self.assertAlmostEqual(row["unweighted.scheduled."+name],ref[term])
            self.assertAlmostEqual(row["scores.scheduled."+name]-row["unweighted.scheduled."+name],
                                   row["difference."+name])
        self.assertLess(row["max_gap"],.08)

    def test_comparison_uses_only_early_scores(self):
        old=p.evaluate(self.t,self.v,self.c,self.z,self.a)
        self.t[:,3]*=-1
        r=p.evaluate(self.t,self.v,self.c,self.z,self.a)
        self.assertEqual(old["scores_ess"],r["scores_ess"])
        self.assertNotEqual(old["scores.scheduled.follow"],r["scores.scheduled.follow"])
        # Both assay visits share trimming cutoffs. Reverse both and the
        # corresponding comparison score for an exact sign reversal.
        self.t[:,2]*=-1
        self.v[:,2]*=-1
        rev=p.evaluate(self.t,self.v,self.c,self.z,self.a)
        self.assertAlmostEqual(old["scores.scheduled.follow"],-rev["scores.scheduled.follow"])

    def test_full_draw(self):
        rng=np.random.default_rng(125)
        n=177
        take=np.arange(101)>0
        m=len(self.v)
        survey=rng.normal(size=(n,5)),rng.normal(size=n),rng.normal(size=(len(take)+m,5))
        c=np.column_stack([np.ones(n),rng.normal(size=(n,5))])
        train=(rng.normal(size=(16,n+len(take)+m)),np.ones((16,n)),c,rng.normal(size=(n,1)))
        serum=(rng.normal(size=(n,21)),rng.normal(size=(2*(len(take)+m),21)),np.ones(n,bool),c)
        prep=([np.arange(n)]*2,survey,train,np.arange(n)%5,serum,take,None,
              self.z,self.a,self.c,np.arange(100),np.arange(m))
        a,_=p.one(prep,1)
        r,_=p.one(prep,1)
        self.assertEqual(a,r)
        for name in ("clinical","scores"):
            get=lambda key:a[name+".scheduled."+key]
            self.assertAlmostEqual(get("follow")-get("prior"),get("change"))


if __name__=="__main__":
    unittest.main()
