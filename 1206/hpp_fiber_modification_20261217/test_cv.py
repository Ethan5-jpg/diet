"""Tests for held-family separation, isolation and gain on a real interaction."""
import unittest
import json
import locked_cv as cv
import numpy as np


class CV(unittest.TestCase):
    def example(self):
        r=np.random.default_rng(711)
        n=310
        g=np.arange(n)//2
        host=r.normal(size=(n,4))
        raw=r.normal(size=(n,4))
        y=host[:,0]+2*raw[:,0]*raw[:,2]+r.normal(size=n)
        ab=r.dirichlet(np.ones(14),size=n)
        return cv.Data("fake",g,host,raw,ab,{"f":(y,np.empty((n,0)))},np.full(n,5))

    def test_isolation(self):
        a=self.example()
        tr=cv.folds(a.g,112)!=0
        self.assertFalse(set(a.g[tr])&set(a.g[~tr]))
        y,c=a.outcomes["f"]
        b,v=cv.lock(a,tr)
        p=cv.predict(a,tr,b,v,y,c)
        y[~tr]=1.e9
        np.testing.assert_allclose(p,cv.predict(a,tr,b,v,y,c))
        a.diet_gut[~tr]+=125
        a.ab[~tr]=a.ab[~tr,::-1]
        w,z=cv.lock(a,tr)
        np.testing.assert_allclose(b[tr],w[tr])
        for k in v:
            np.testing.assert_allclose(v[k][tr],z[k][tr])
        self.assertGreater(np.linalg.norm(p[:,1]-p[:,0]),0.)

    def test_outcome(self):
        m=cv.evaluate(self.example())
        self.assertGreater(m["f"]["rows"]["shannon"]["pp"],24)
        self.assertEqual(m["f"]["rows"]["shannon"]["positive"],cv.FOLDS*len(cv.SEEDS))
        json.dumps(m,allow_nan=False)


if __name__=="__main__":
    unittest.main()
