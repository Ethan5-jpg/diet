import unittest
import selected_cv as sc
import numpy as np


class Predict(unittest.TestCase):
    def test_fold_isolation(self):
        r=np.random.default_rng(9234)
        c=r.normal(size=(128,3))
        raw=r.normal(size=(len(c),3))
        raw[:,2]=r.random(len(c))>.5
        prior=r.normal(size=(len(c),1))
        response=r.normal(size=len(c))
        train=np.arange(len(c))>=22
        for name in ("pe_history","diet_change","regional_stool"):
            values=raw[:,:2] if name=="regional_stool" else raw
            main,mod=sc.features(name,c,values,None,prior,train)
            base=sc.fitted(main,mod,response,train)
            second=sc.fitted(main,mod,response+99*(~train),train)
            np.testing.assert_allclose(base,second)
            self.assertEqual(base.shape,(128,2))

    def test_profile(self):
        r=np.random.default_rng(23)
        n=130
        x,z=r.normal(size=(2,n))
        labels=np.c_[r.normal(size=n),x*z+.15*r.normal(size=n)]
        c=r.normal(size=(n,3))
        table=sc.evaluate("regional_diary",np.arange(n)//2,c,np.c_[x,z],None,labels)
        self.assertGreater(table["follow"]["pct"],45.)
        self.assertEqual(table["follow"]["wins"],len(sc.SEEDS))


if __name__=="__main__":
    unittest.main()
