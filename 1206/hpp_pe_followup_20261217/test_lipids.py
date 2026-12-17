import unittest
from unittest.mock import patch
from types import SimpleNamespace
import pe_core as p
import pe_lipids as lip
import pe_flank_food as food
import pandas as pd
import numpy as np


class Lipids(unittest.TestCase):
    def test_availability(self):
        names=["lipid:"+k+"_"+str(i) for k in ("pe","pc") for i in range(5)]
        t=pd.DataFrame(index=range(4))
        a=np.arange(40.).reshape(4,10)
        y=a.copy()
        y[0,0]=np.nan
        a[1,2]=np.nan
        expected=np.array([2.5,12.,22.,32.])
        r=SimpleNamespace(recipe=(names,None),waves=[pd.DataFrame(z,columns=names) for z in (a,y)],t=t,
            pairs={"pe":np.c_[expected,expected]},sel=np.ones(4,bool),names=names[:5])
        with patch.object(p.io.s,"scale_apply",side_effect=lambda x,k:(np.nan_to_num(x),)):
            z=lip.panels(r)
        self.assertTrue(np.isnan(z["complete"][:2]).all())
        self.assertTrue(np.isnan(z["pe_0"][0]).all())
        self.assertTrue(np.allclose(z["omit_pe_0"][0],2.5))
        self.assertTrue(np.allclose(z["others"],z["pc"]))

    def test_dates(self):
        w=pd.Timestamp("2021-01-01")
        t=pd.DataFrame({"y1":[w],"gut2_date":[w+pd.Timedelta(days=5)]},index=[4])
        q=pd.DataFrame({food.PID:[4]*6,"date":pd.date_range(w,periods=6),
              "energy_kcal":1000.,"density":15.,"veg":1.,"vf":1.})
        row,ok=food.rows(t,q)
        self.assertTrue(ok[0])
        self.assertEqual(row.days.iloc[0],4)
        self.assertFalse(food.rows(t,q.iloc[:3])[1][0])
