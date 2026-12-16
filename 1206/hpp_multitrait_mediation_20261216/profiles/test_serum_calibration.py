import unittest
import serum_calibration as f
import numpy as np


class CalibrationTests(unittest.TestCase):
    def test_joint(self):
        rng=np.random.default_rng(640)
        w,x=rng.normal(size=(2,320,2))
        u,z=rng.normal(size=(2,len(w)))
        mat=np.array([[.86,-.10],[.48,.69],[.41,-.20]])
        donor=np.column_stack([w,u])@mat
        receiver=np.column_stack([x,z])@mat
        y=.7*z+receiver@np.array([-.38,.95])
        info,rows=f.regression(donor,w,u,x,z,np.column_stack([y,-y]))
        self.assertAlmostEqual(rows[0]["b"],.7)
        self.assertAlmostEqual(rows[0]["direct"],-.38)
        self.assertAlmostEqual(rows[0]["direct_upf"],.95)
        self.assertAlmostEqual(rows[1]["ab"],-.7*info["a"])
        self.assertAlmostEqual(rows[0]["ab_upf"],.7*info["a_upf"])
        with self.assertRaises(ValueError):
            f.regression(donor,w[:,[1,1]],u,x,z,y[:,None])

    def test_original(self):
        rng=np.random.default_rng(591)
        v=rng.normal(size=(500,3))
        a=v[:,:2]+v[:,1:]+rng.normal(size=(500,2))
        c=np.ones((len(v),1))
        u,l=rng.normal(size=(2,len(v)))
        x=rng.normal(size=(160,3))
        t=rng.normal(size=len(x))
        y=rng.normal(size=(len(x),2))
        h=np.ones((len(t),1))
        after=f.estimates((c,a,v,u,l),(h,x,t,y))
        before=f.d.estimate((c,np.column_stack([a[:,0],v[:,0],u]),l),(h,np.column_stack([x[:,0],t]),y))
        for k in f.m.TESTS:
            self.assertAlmostEqual(before[k+".ab"],after["plant."+k+".ab"])
