import unittest
from unittest.mock import patch
import pe_expanded as ex
import numpy as np
import pandas as pd


class Reports(unittest.TestCase):
    def test_times(self):
        col=ex.p.co.STABLE
        w=pd.Timestamp("2020-01-01")
        q=pd.DataFrame({col:[0,0,1,0,0,0,-3],"question":w})
        r=pd.DataFrame({col:[0,1,1,1,2,-3,1],
            "question":w+pd.to_timedelta([370,350,350,610,100,350,350],unit="D")})
        a=pd.DataFrame({"first":[w+pd.Timedelta(days=1)]*7,"last":w+pd.Timedelta(days=10)})
        b=a+pd.Timedelta(days=365)
        u=ex.subsets(q,r,a,b)
        self.assertEqual(u["past"].sum(),6)
        self.assertEqual(u["repeated"].sum(),3)
        self.assertEqual(u["new"].sum(),2)
        self.assertEqual(u["before"].sum(),1)
        self.assertEqual(u["question"].sum(),3)
        self.assertEqual(u["persistent"].sum(),1)

    def test_increases(self):
        rng=np.random.default_rng(18009)
        n=160
        w=pd.Timestamp("2019-01-01")
        d=rng.integers(0,2,n)
        h=pd.DataFrame({ex.FAM:np.arange(n),"sex_code":rng.integers(0,2,n),"age_calendar_years":rng.uniform(30,60,n)})
        a=pd.DataFrame({"first":[w]*n,"days":8})
        b=a.assign(first=w+pd.Timedelta(days=354))
        q0=pd.DataFrame({ex.p.co.STABLE:rng.integers(0,2,n),"question":w})
        q1=pd.DataFrame({ex.p.co.STABLE:d,"question":w+pd.Timedelta(days=342)})
        x=pd.DataFrame({"veg":rng.uniform(0,5,n)})
        y=x+((d+rng.normal(size=n)*.05)[:,None])
        with patch.object(ex,"foods",return_value=[x,y]),patch.object(ex.p.co,"quantities",return_value=x):
            result=ex.analyze(h,q0,q1,a,b,{k:pd.Series(np.ones(n,bool)) for k in ("past","new")})
        self.assertAlmostEqual(result["new"]["rows"]["veg"]["difference"]["beta"],1.,delta=.03)
