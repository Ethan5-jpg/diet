import unittest
import numpy as np
import real_diary as r
import class_shift as shift


class Longitudinal(unittest.TestCase):
    def test_paired_availability(self):
        x=np.arange(16,dtype=float).reshape(2,2,4)
        cover=np.array([[1,1,1,0],[1,0,0,1]],bool)
        a=shift.averages(x,cover,np.ones(4,bool))
        np.testing.assert_allclose(a[0],[1.,5.])
        self.assertTrue(np.isnan(a[1]).all())

    def test_recovery(self):
        rng=np.random.default_rng(456)
        n=330
        m=rng.normal(size=(n,2))
        y=rng.normal(size=(n,2))
        scores=rng.normal(size=(n,2))
        c=np.c_[np.ones(n),rng.normal(size=n)]
        diet=rng.normal(size=(n,6))
        scores[:,1]+=2*m[:,0]*(diet[:,1]-diet[:,0])
        result=r.point(c,diet,m,y,scores)
        self.assertGreater(result["score.shannon"],.65)
        old=r.sh.changes(c,diet,scores.T.ravel())
        self.assertAlmostEqual(result["score.track"],old["other_foods"])
        self.assertEqual(len(result),9)


if __name__=="__main__":
    unittest.main()
