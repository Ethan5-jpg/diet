import unittest
import serum_overlap as p
import numpy as np


class Overlap(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(39)
        self.x=rng.normal(size=(97,8))
        self.v=rng.normal(size=(233,8))
        self.x[:,1]+=1.2
        self.c=np.column_stack([np.ones(97),rng.normal(size=(97,2))])
        self.data=rng.normal(size=(97,4))

    def test_calibration(self):
        x,v=self.x,self.v
        w,u,m=p.overlap(x,v)
        self.assertAlmostEqual(w.sum(),1.)
        self.assertAlmostEqual(u.sum(),1.)
        self.assertTrue((w*m*len(x)<=1.).all())
        self.assertLess(np.max(abs(w@x-u@v)),.05)
        rev1,rev2,m2=p.overlap(v,x)
        self.assertAlmostEqual(len(w)*m,len(u)*m2)
        np.testing.assert_allclose(rev2,w)
        np.testing.assert_allclose(rev1,u)

    def test_no_heterogeneity(self):
        w,u,mass=p.overlap(np.ones((45,5)),np.ones((66,5)))
        np.testing.assert_allclose(w,1/45.)
        np.testing.assert_allclose(u,1/66.)
        self.assertAlmostEqual(mass,66/111.)

    def test_separation(self):
        w,u,mass=p.overlap(np.ones((100,1)),-np.ones((100,1)))
        self.assertTrue(0<mass<.03)
        self.assertAlmostEqual((w@w)**-1,100)
        # The uniform weights under complete separation have high effective
        # size but fail the balance diagnostic, so inspect all three metrics.
        self.assertAlmostEqual(w.sum()+u.sum(),2.)

    def test_boot(self):
        rows=p.boot(self.c,self.data,self.x,self.v,(0,3,5,8),
                    np.arange(97),np.arange(233),20)
        self.assertEqual(len(rows),36)
        for k in p.sel.SPEC[1:]:
            v=lambda name:rows[k+"."+name]["value"]
            self.assertAlmostEqual(v("change"),v("follow")-v("prior"))


if __name__=="__main__":
    unittest.main()
