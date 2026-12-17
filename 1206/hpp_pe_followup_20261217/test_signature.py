import unittest
import pe_signature as sig
import pe_switch as sw
import numpy as np
import pandas as pd


class Signature(unittest.TestCase):
    def test_contrast(self):
        rng=np.random.default_rng(405)
        n=220
        d=rng.integers(0,2,n)
        x,z,t,u,v=rng.normal(size=(5,n))
        c=np.c_[np.ones(n),t]
        m=x+.5*x*z-.25*x*z*d+.3*t+u
        y=-.4*x*z*d+2*m-.6*m*z+.7*m*z*d+.2*t+x*m
        r=sig.contrast(c,x,z,d,m,y)
        self.assertAlmostEqual(r["adjusted"],-.4)
        self.assertAlmostEqual(r["no_b"],2)
        self.assertAlmostEqual(r["yes_b"],2)
        expected=(r["yes_high"]-r["yes_low"]-r["no_high"]+r["no_low"])/2
        self.assertAlmostEqual(r["difference"],expected)
        g=np.arange(n)
        row=sig.st.single(c,x,d,z,y+v,g)[0]
        self.assertAlmostEqual(sig.contrast(c,x,z,d,m,y+v)["reduced"],row["gap"]["beta"])

    def test_projection(self):
        rng=np.random.default_rng(411)
        a=rng.uniform(size=(15,99))
        x=rng.normal(size=(85,2))
        c=np.ones((85,1))
        def run(xx):
            return sig.rr.ridge(np.log(a),np.ones_like(a[:,:85]),c,xx,np.arange(85),np.arange(85,99))[0]
        pair=run(x)
        self.assertEqual(pair.shape,(14,2))
        self.assertTrue(np.allclose(pair[:,0],run(x[:,[0]])[:,0]))
        self.assertTrue(np.allclose(pair[:,1],run(x[:,[1]])[:,0]))

    def test_report(self):
        col=sig.p.co.STABLE
        day=pd.Timestamp("2021-01-01")
        t=pd.DataFrame({"gut_date":[day]*6,"r_gut_date":day+pd.Timedelta(days=30),
                        "first":day-pd.Timedelta(days=5)})
        q=pd.DataFrame({col:[0,2,1,0,-3,0],"question":day-pd.Timedelta(days=6)})
        follow=pd.DataFrame({col:[1,0,2,0,2,np.nan],
            "question":day+pd.to_timedelta([0,3,4,5,6,7],unit="D")})
        f,d,b=sw.flags(t,q,follow)
        self.assertEqual(f["prior"].sum(),5)
        self.assertEqual(f["repeat"].sum(),4)
        self.assertEqual(f["ordered_repeat"].sum(),3)
        self.assertEqual(f["new"].sum(),2)
        self.assertEqual(b[f["new"]].sum(),1)
