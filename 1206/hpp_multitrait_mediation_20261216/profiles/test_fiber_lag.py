import unittest
import fiber_lag as l
import numpy as np
import pandas as pd


class Lag(unittest.TestCase):
    def test_strict_time(self):
        t=pd.DataFrame({"m_fwd":1.,"m2":1.,"first":4,"gut_date":7,"r_gut_date":411,
                        "r_first":405,"r_ordered":True,"r_gap":404},index=range(4))
        z=pd.DataFrame({"stool":1.,"diary":1.,"stool_date":5,"diary_date":2,"later":1.,
                        "later_date":[211,405,411,7]})
        for k,n in zip(l.CONDITIONS,[2,2,1]):
            self.assertEqual(int(l.admissible(t,z,k).sum()),n)

    def test_asymmetric_paths(self):
        rng=np.random.default_rng(1772)
        n=2200
        x,y0,e,h,i=rng.normal(size=(5,n))
        m0=.3*x+.5*y0+e
        m1=.65*m0+h
        y1=.6*y0-.7*m0+i
        v=np.stack([x,m0,m1,y0,y1],axis=1)
        g=np.arange(n)//2
        c=np.ones((n,1))
        r=l.cross(c,v,g)
        self.assertLess(r["m_y"]["value"],-.4)
        self.assertLess(abs(r["y_m"]["value"]),.06)
        self.assertLess(r["p_gap"],.001)
        swap=l.cross(c,v[:,[0,3,4,1,2]],g)
        self.assertAlmostEqual(r["gap"],-swap["gap"])
        self.assertAlmostEqual(r["p_gap"],swap["p_gap"])

    def test_influence(self):
        rng=np.random.default_rng(921)
        n=117
        c=np.column_stack([np.ones(n),rng.normal(size=n)])
        x,y=l.zscore(rng.normal(size=(n,2))).T
        beta,inf=l.coefficient(c,x,y)
        w=np.ones(n)
        w[5]+=.0001
        z=np.column_stack([x,y])
        z-=np.average(z,axis=0,weights=w)
        z/=np.sqrt(np.average(z*z,axis=0,weights=w))
        u=np.sqrt(w[:,None])
        re=np.linalg.lstsq(u*np.column_stack([c,z[:,0]]),u[:,0]*z[:,1],rcond=None)[0]
        self.assertAlmostEqual((re[-1]-beta)/.0001,inf[5],places=6)
