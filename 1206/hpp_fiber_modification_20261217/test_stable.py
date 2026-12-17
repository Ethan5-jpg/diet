import unittest
import stable_cv as s
import test_cv
import numpy as np


class Shrink(unittest.TestCase):
    def test_common_baseline(self):
        a=test_cv.CV().example()
        train=s.cv.folds(a.g,416)!=0
        base,terms=s.cv.lock(a,train)
        y,c=a.outcomes["f"]
        # Near collinearity in train; a noisier predictor at test.
        x=base[:,0].copy()
        x[~train]*=2.
        x[train]+=1.e-4*np.arange(train.sum())/len(train)
        w=np.c_[base,x]
        original=s.cv.predict(a,train,w,terms,y,c)
        fixed,zmax=s.safe(a,train,w,terms,y,c)
        np.testing.assert_allclose(original[:,0],fixed[:,0])
        self.assertLess(zmax,10.)
        self.assertGreater(s.diagnostic(train,w,terms,c)["maximum"],100.)


if __name__=="__main__":
    unittest.main()
