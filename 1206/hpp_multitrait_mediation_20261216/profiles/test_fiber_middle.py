import unittest
import fiber_middle as m
import numpy as np
import pandas as pd


class MiddleTests(unittest.TestCase):
    def test_dates_and_people(self):
        day=pd.to_datetime(["2020-02-02","2020-02-03","2020-02-04"])
        t=pd.DataFrame(dict(serum_day=day),index=["a","b","c"])
        z=pd.DataFrame(dict(stool=[1.,2.,3.],stool_date=day,later=[2.,3.,4.],later_date=day),index=t.index)
        dates=pd.DataFrame(dict(later_date=day),index=t.index)
        z.loc["b","stool_date"]=day[0]
        z.loc["c","later"]=np.nan
        cal={"bmi":z.iloc[::-1],"fatmass":dates}
        self.assertEqual(m.restrict(t,cal,"bmi","entry").candidate.tolist(),[1.,3.])
        self.assertEqual(m.restrict(t,cal,"bmi","later").candidate.tolist(),[2.,3.])

    def test_absolute_gap(self):
        r=np.random.default_rng(23)
        n=1200
        x=r.normal(size=n)
        g=x+r.normal(size=n)
        y=g[:,None]*np.array([0.,-.42,.99,-1.09])+r.normal(size=(n,4))
        c=np.column_stack([np.ones(n),r.normal(size=n)])
        families=np.arange(n)//2
        row=m.four(c,x,g,y,families)
        self.assertTrue(row["inside"])
        self.assertLess(row["rank"],.01)
        alt=m.four(c,2*x,g+2,y*np.array([3.,-1.,2.,-1.]),families)
        self.assertAlmostEqual(alt["rank"],row["rank"])
        rev=m.four(c,x,g,y[:,[0,2,1,3]],families)
        self.assertFalse(rev["inside"])
        self.assertGreater(rev["rank"],.5)

    def test_account_for_untested(self):
        r={"joint":.0001,"rank":.02}
        n=m.correct({"one":{"common":r},"absent":{}})
        self.assertAlmostEqual(r["joint_holm"],n*.0001)
        self.assertEqual(r["rank_holm"],1.)
