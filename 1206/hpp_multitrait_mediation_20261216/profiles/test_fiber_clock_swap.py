import unittest
import fiber_clock_swap as w
import numpy as np
import pandas as pd


class TemporalControls(unittest.TestCase):
    def test_symmetry(self):
        rng=np.random.default_rng(315)
        n=800
        x,t=rng.normal(size=(2,n))
        c=np.column_stack([np.ones(n),t])
        m=rng.normal(size=(n,2))+x[:,None]*.5
        y=m*.4+rng.normal(size=m.shape)
        g=np.arange(n)//2
        f=w.compare(c,x,m,y,g)
        rev=w.compare(c,x,m[:,::-1],y,g)
        for k in w.KEYS:
            for pre in ("","joint_"):
                a=f[k][pre+"difference"]
                b=rev[k][pre+"difference"]
                self.assertAlmostEqual(a["value"],-b["value"])
                self.assertAlmostEqual(a["se"],b["se"])

    def test_strict_timing(self):
        j=pd.Timestamp("2020-01-01")
        t=pd.DataFrame({"gut_date":j,"r_gut_date":j+pd.Timedelta(days=500),"r_gap":500,
                        "last":j-pd.Timedelta(days=1),"m_fwd":1.,"m2":.5},index=range(5))
        z=pd.DataFrame({"later_date":j+pd.to_timedelta([89,90,499,500,501],unit="D")})
        self.assertEqual(w.temporal(t,z,"common").tolist(),[False,True,True,False,False])
        self.assertEqual(w.temporal(t,z,"distant_after").tolist(),[False,True,False,False,False])
