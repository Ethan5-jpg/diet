import unittest
import serum_cohort as c
import numpy as np
import pandas as pd


class CohortTests(unittest.TestCase):
    def test_units(self):
        t=pd.DataFrame()
        for k in c.FOODS:
            m,a=c.fields(k)
            t[m]=[1,0,np.nan,-1,-3,2,np.nan,0,np.inf]
            t[a]=[np.nan,np.nan,-10,-1,-3,-10,np.nan,-3,np.nan]
        self.assertIn("diet_cooked_vegetable_intake_choice",t)
        v=c.quantities(t)
        self.assertEqual(v.shape,(9,6))
        self.assertTrue((v.iloc[:3].mean(axis=1)==[1,0,.5]).all())
        self.assertTrue(v.iloc[3:].isna().all().all())
        self.assertEqual(c.quantities(t,less=.25).iloc[2,0],.25)

    def test_linkage(self):
        # Intermediate family members absent from both panels must still link them.
        host=pd.Series([6,6,5,5,7,np.nan],index=range(1,7))
        links=pd.Series([8,8,5,9,5],index=[2,3,5,6,7])
        g=c.components(host,links)
        self.assertEqual(g.loc[1],g.loc[4])
        self.assertEqual(g.loc[5],g.loc[7])
        self.assertNotEqual(g.loc[1],g.loc[7])
        self.assertEqual(g.nunique(),3)
        d=pd.DataFrame({c.FAM:[100,100,101]},index=[4,6,5])
        self.assertEqual(c.excluded(d,host.iloc[[0]],g).tolist(),[True,True,False])
        with self.assertRaises(ValueError):
            c.excluded(d,pd.Series([5],index=[11]),g)

    def test_time_boundaries(self):
        ref=pd.Timestamp("2005-04-10")
        def times(z):
            return ref+pd.to_timedelta(z,unit="d")
        t=pd.DataFrame(dict(y0=times([-5,-5,-5,-5,-5,-5,-5,-5,0,-5,-5,-5]),
                            gut_date=ref,y1=times([90,1095,89,1096]+[365]*8),
                            question=times([-1,-365,-1,-1,0,-366,-6,-6,-5,-5,None,-10]),
                            nfood=[4]*6+[3,4,4,4,4,6],repeat_form=[False]*7+[True]+[False]*4))
        v=c.clock(t)
        self.assertEqual(np.flatnonzero(v["ordered"]).tolist(),[0,1,9,11])
        self.assertEqual(np.flatnonzero(v["before_blood"]).tolist(),[1,11])
        self.assertFalse(v["paired"][8])
