import unittest
import numpy as np
import molecule_cv as m
import history_panel as h
import lysope_specificity as s


class Search(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(360)
        n=181
        self.g=np.arange(n)//2
        self.x,self.z,self.prior=rng.normal(size=(3,n))
        self.c=rng.normal(size=(n,4))
        self.d=rng.integers(0,2,n).astype(float)
        self.y=self.x*self.z*(1.-2*self.d)+rng.normal(size=n)

    def test_gap(self):
        c=np.c_[self.c,np.ones(len(self.g))]
        a,w=h.history(c,self.x,self.z,self.d,self.y,self.g,self.prior)
        b=s.moderation(np.c_[c,self.prior],self.x,self.z,self.y,self.g,self.d,self.prior)
        self.assertAlmostEqual(a["beta"],b["gap"]["beta"])
        self.assertAlmostEqual(a["se"],b["gap"]["se"])
        self.assertAlmostEqual(np.linalg.norm(w),1.)

    def test_ranking_is_train_only(self):
        y=np.c_[self.prior,self.y]
        tr=self.g>20
        a=m.candidate(self.c,self.x,self.z,y,self.g,tr)
        y[~tr]=90000
        b=m.candidate(self.c,self.x,self.z,y,self.g,tr)
        self.assertEqual(list(a),list(m.CLOCKS))
        for key in a:
            self.assertAlmostEqual(a[key][0],b[key][0])
            self.assertFalse(np.allclose(a[key][2],b[key][2]))


if __name__=="__main__":
    unittest.main()
