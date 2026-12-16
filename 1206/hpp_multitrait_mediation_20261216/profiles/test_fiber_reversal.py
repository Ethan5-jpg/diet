import unittest
import fiber_reversal as r
import numpy as np
import pandas as pd


class ReversalTests(unittest.TestCase):
    def test_calendar(self):
        dt=pd.Timestamp("2021-04-01")
        day=lambda k:dt+pd.Timedelta(days=k)
        t=pd.DataFrame(dict(first=day(0),last=day(5),gut_date=day(7),r_first=day(398),
                            r_last=day(405),r_gut_date=day(410),r_gap=403,r_ordered=True,
                            m2=.7,r_fiber=8),index=range(5))
        t.loc[2,"r_gut_date"]=day(405)
        t.loc[3,"r_fiber"]=np.nan
        days=pd.Series([day(397),day(398),day(380),day(375),day(7)])
        self.assertEqual(r.ordered(t,days).tolist(),[True,False,False,False,False])

    def test_combinations(self):
        rng=np.random.default_rng(94)
        n=800
        g=np.arange(n)//2
        c=np.ones((n,1))
        x=rng.normal(size=(n,2))
        m=x+rng.normal(size=x.shape)
        y=m[:,0,None]*np.array([.1,.2,-1.,.15])+rng.normal(size=(n,4))
        ans=r.compare(c,x,m,y,g)["ratio"]
        other=r.compare(c,x[:,::-1],m[:,::-1],y,g)["ratio"]
        self.assertTrue(ans["pre"]["value"]<-.7)
        self.assertAlmostEqual(ans["post_both"]["value"],other["pre"]["value"])
        self.assertAlmostEqual(ans["minus_post_both"]["value"],-other["minus_post_both"]["value"])
        self.assertAlmostEqual(ans["minus_post_both"]["se"],other["minus_post_both"]["se"])
        for k in ("post_both","post_diary","post_stool"):
            self.assertAlmostEqual(ans["pre"]["value"]-ans[k]["value"],ans["minus_"+k]["value"])
