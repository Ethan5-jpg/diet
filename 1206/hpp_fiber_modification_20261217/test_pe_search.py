import unittest
import numpy as np
import pe_search as ps


class Selected(unittest.TestCase):
    def test_rank_and_predictions(self):
        r=np.random.default_rng(4188)
        n=130
        g=np.arange(n)//2
        train=g<52
        d=r.integers(0,2,n)
        v=r.normal(size=(n,2))
        c=r.normal(size=(n,4))
        base,p=ps.design(c,v,d,train)
        y=p[:,0]+r.normal(size=n)*.1
        before=ps.rank(base,p,y,train,g)
        altered=y+(~train)*5
        self.assertAlmostEqual(before,ps.rank(base,p,altered,train,g))
        a=ps.compare(base,p,y,train,.05)
        b=ps.compare(base,p,altered,train,.05)
        self.assertEqual(len(a),sum(~train))
        self.assertTrue((b.mean(0)>a.mean(0)).all())

    def test_loss_units(self):
        n=82
        block=np.tile(np.array([4.,2.,1.])[None,None,:],(3,n,1))
        q=ps.summary(block,np.arange(n))
        self.assertAlmostEqual(q["added_v_mean"]["pct"],75.)
        self.assertAlmostEqual(q["gain"]["pct"],50.)
        self.assertEqual(q["wins"],3)


if __name__=="__main__":
    unittest.main()
