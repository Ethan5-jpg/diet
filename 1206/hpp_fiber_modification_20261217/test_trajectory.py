import unittest
import json
import trajectory as tr
import day_audit as day
import numpy as np
import pandas as pd


class Trajectory(unittest.TestCase):
    def test_parametrization(self):
        rng=np.random.default_rng(426)
        n=350
        x0,x1,z=rng.normal(size=(3,n))
        g=np.arange(n)//2
        c=np.c_[np.ones(n),rng.normal(size=n)]
        y=(x1-x0)*z+.02*rng.normal(size=n)
        b=tr.clocks(x0,x1,z,c,y,g)
        self.assertAlmostEqual(b["within"]["beta"],1.,places=2)
        self.assertAlmostEqual(b["between"]["beta"],0.,places=2)
        json.dumps(b,allow_nan=False)

    def test_first_days(self):
        t=pd.DataFrame(index=[1,2])
        q=pd.DataFrame({day.PID:[1,1,1,1,2],"lag":[-1,0,1,90,91],"density":[3,4,5,6,7],
                        "energy_kcal":1500,"research_stage":day.FIRST})
        q["date"]=pd.Timestamp("2020-01-01")+pd.to_timedelta(q.lag,unit="D")
        d=day.split(t,q,day.FIRST,1,90)
        self.assertEqual(d.loc[1,"fiber"],5.5)
        self.assertTrue(np.isnan(d.loc[2,"fiber"]))


if __name__=="__main__":
    unittest.main()
