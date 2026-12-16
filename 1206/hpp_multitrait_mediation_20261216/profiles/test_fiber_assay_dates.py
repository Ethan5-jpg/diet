import unittest
import fiber_assay_dates as m
import numpy as np
import pandas as pd


class DateTests(unittest.TestCase):
    def setUp(self):
        self.zero=pd.Timestamp("2021-03-01")
        self.day=lambda x:self.zero+pd.Timedelta(days=x)

    def test_boundaries(self):
        offsets=[-21,-20,-7,-6,-1,0,1,89,90,1095,1096]
        d=pd.Series(list(map(self.day,offsets)))
        base=pd.Series([self.zero]*len(d))
        v=m.intervals(d,d,base-pd.Timedelta(days=20),base-pd.Timedelta(days=7),base)
        self.assertEqual(sum(v["after_diary"]),2)
        self.assertEqual(sum(v["target"]),2)
        self.assertEqual(sum(v["after"]),5)
        self.assertEqual(sum(v["short"]),2)
        self.assertEqual(sum(v["touches_diary"]),2)
        v=m.intervals(d,d+pd.Timedelta(days=5),base-pd.Timedelta(days=20),base-pd.Timedelta(days=7),base)
        self.assertEqual(sum(v["touches_stool"]),2)
        self.assertEqual(sum(v["target"]),1)

    def test_duplicate_ids_missing_fields(self):
        d=pd.DataFrame({"first":self.day(-8),"last":self.day(-4),"gut_date":self.zero,
                        m.FAM:[10,10,11]},index=[2,4,6])
        cols=list("abcde")
        t=pd.DataFrame(np.ones((5,len(cols))),columns=cols)
        t[m.PID]=[2,2,4,6,6]
        t["begin"]=t["end"]=list(map(self.day,[-10,91,90,100,110]))
        t.loc[0,"a"]=np.nan
        t.loc[2,["a","b"]]=np.nan
        page=m.summarize(d,t,cols,pd.Series([False,True,True],index=d.index))
        self.assertEqual(page["bands"]["target"]["n"],2)
        self.assertEqual(page["bands"]["target"]["any"],3)
        self.assertEqual(page["bands"]["target"]["max_field"],3)
        self.assertEqual(page["bands"]["target"]["held"],1)
        self.assertEqual(page["bands"]["short"]["max_field"],0)
        self.assertEqual(page["paired"]["after"],1)
        self.assertEqual(m.show(2),"<10")
