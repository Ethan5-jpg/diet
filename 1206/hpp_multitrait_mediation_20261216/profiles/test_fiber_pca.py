import unittest
import fiber_pca as p
import numpy as np


class PCATests(unittest.TestCase):
    def setUp(self):
        self.r=np.random.default_rng(201)
        self.z=self.r.normal(size=(300,14))*np.arange(1,15)
        self.v=self.r.normal(size=(240,14))
        self.b=self.r.normal(size=14)
        self.names=list("abcdefghijklmn")

    def test_orientation_and_independence(self):
        center,w,mass=p.directions(self.z)
        self.assertTrue(np.allclose(center,self.z.mean(0)))
        self.assertTrue((w[np.argmax(abs(w),axis=0),np.arange(5)]>0).all())
        self.assertTrue(np.allclose(w.T@w,np.eye(5)))
        self.assertTrue((np.diff(mass)<0).all())
        self.assertLess(mass.sum(),1.)
        data,one=p.components(self.z,self.v,self.b,self.names)
        alt,two=p.components(self.z,-self.v,-self.b,self.names)
        self.assertEqual(one["loadings"],two["loadings"])
        self.assertAlmostEqual(one["explained"],two["explained"])
        self.assertTrue(np.allclose(data[3],data[1].sum(1)+data[2]))

    def test_sum(self):
        data,meta=p.components(self.z,self.v,self.b,self.names)
        x=self.r.normal(size=len(self.v))
        m=x+self.r.normal(size=len(x))
        row=p.evaluate(np.ones((len(x),1)),x,m,np.arange(len(x)),data)
        parts=sum(v["ab"] for k,v in row.items() if k.startswith("part"))
        self.assertAlmostEqual(parts+row["remainder"]["ab"],row["untrimmed"]["ab"])
        self.assertTrue(0< meta["explained"]<1)

    def test_no_variation(self):
        with self.assertRaises(ValueError):
            p.directions(np.ones((100,8)))
