import unittest
import numpy as np
import pandas as pd
import lysope_specificity as s
import clinical_later as c


class Specificity(unittest.TestCase):
    def test_contrast(self):
        rng=np.random.default_rng(83)
        n=610
        x,other,z,u=rng.normal(size=(4,n))
        y=x*z-.2*other*z+rng.normal(size=n)
        g=np.arange(n)//2
        cov=np.c_[np.ones(n),u]
        v=s.compare(cov,x,z,other,z,y,g)
        self.assertGreater(v["gap"]["beta"],.8)
        self.assertAlmostEqual(v["joint_gap"]["beta"],1.2,delta=.15)
        self.assertLess(v["joint_gap"]["p"],1.e-12)
        d=(u>.0).astype(float)
        q=s.moderation(cov,x,z,y-2*x*z*d,g,d)
        self.assertAlmostEqual(q["gap"]["beta"],-2.,delta=.22)

    def test_next_measurement(self):
        origin=pd.Timestamp("2020-01-01")
        t=pd.DataFrame(dict(gut_date=[origin],end2=[origin+pd.Timedelta(days=638)]),index=["a"])
        days=origin+pd.to_timedelta([-20,-12,240,638,639,741],unit="D")
        z=pd.DataFrame({c.PID:["a"]*6,"date":days,"tg":[1,2,3,4,5,6]})
        result=c.nearest(t,z,"tg")
        self.assertEqual(result.stool.iloc[0],2)
        self.assertEqual(result.later.iloc[0],5)


if __name__=="__main__":
    unittest.main()
