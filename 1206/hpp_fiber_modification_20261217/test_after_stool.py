"""Clock boundaries and a simulation with stronger responses at higher Z."""
import unittest
import json
import after_stool as a
import pandas as pd
import numpy as np


class Timing(unittest.TestCase):
    def test_strict(self):
        day=lambda x:pd.to_datetime(pd.Series(x),unit="D",origin="2016-01-01")
        self.assertEqual(a.ordered(day([0]*8),day([1,1,0,89,91,4,1,1]),
                                  day([1,1,2,90,93,2,2,2]),day([90,89,97,90,110,98,1095,1096])).tolist(),
                         [True,False,False,False,True,False,True,False])

    def test_controls(self):
        n=420
        rng=np.random.default_rng(426)
        x,x0,m,h,p=rng.normal(size=(5,n))
        t=pd.DataFrame(dict(x2=x,x1=x0,score=m,shannon=h,three=p,sex_code=rng.integers(0,2,n),
                            age_calendar_years=50+10*rng.normal(size=n)))
        t[a.FAM]=np.arange(n)//2
        t["gut_date"]=pd.Timestamp("2019-01-01")+pd.to_timedelta(np.arange(n),unit="D")
        t["q2"]=t.gut_date+pd.Timedelta(days=671)
        t["start2"]=t["end2"]=pd.NaT
        prev=rng.normal(size=n)
        z=pd.DataFrame(dict(stool_date=t.gut_date-pd.Timedelta(days=5),stool=prev,
                            later_date=t.q2+pd.Timedelta(days=2),later=.6*prev+h*x+2*x0*h+rng.normal(size=n)))
        rows=a.test(t,z,"serum","survey",True,"past_food")
        self.assertGreater(rows["conditioned.shannon"]["beta"],.2)
        self.assertLess(rows["change.shannon"]["p"],.001)
        self.assertEqual(a.test(t,z,"serum","survey",True,"lag7"),{})
        json.dumps(rows,allow_nan=False)


if __name__=="__main__":
    unittest.main()
