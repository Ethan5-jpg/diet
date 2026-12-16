import unittest
import serum_comparators as a
import numpy as np
import pandas as pd


class BenchmarkTests(unittest.TestCase):
    def test_calendar(self):
        ref=pd.Timestamp("2019-10-10")
        d=pd.DataFrame({"gut_date":ref},index=[1,2,3])
        z=pd.DataFrame({a.PID:[1,1,1,2,2,3],"tg":[1,2,3,4,5,6],
                        "date":ref+pd.to_timedelta([89,90,100,-1,1095,1096],unit="d")})
        y,d0=a.closest(d,z,"tg")
        self.assertAlmostEqual(y.loc[1],np.log(2.))
        self.assertAlmostEqual(y.loc[2],np.log(5.))
        self.assertTrue(pd.isna(y.loc[3]))
        self.assertEqual((d0.loc[1]-ref).days,90)

    def test_comparison(self):
        rng=np.random.default_rng(406)
        n=127
        u=pd.DataFrame({a.FAM:np.arange(n),"x_predicted":rng.normal(size=n),
                        "sex_code":rng.integers(2,size=n),"age_calendar_years":rng.normal(50,8,n),
                        "gut_date":pd.Timestamp("2018-10-10"),"y1":pd.Timestamp("2020-10-10")})
        u["micro"]=u.x_predicted+rng.normal(size=n)
        y=pd.DataFrame(dict(serum=u.micro+rng.normal(size=n)))
        y["other"]=-y.serum
        y.loc[4,"other"]=np.nan
        v=a.compare(u,y,["serum","other"],draws=12)
        self.assertEqual(v["n"],126)
        np.testing.assert_allclose(v["stats"]["above_other"]["limits"],0.,atol=1.e-10)
        dates=pd.DataFrame({"serum":u.gut_date-pd.Timedelta(days=1)})
        with self.assertRaises(ValueError):
            a.window(u,y,dates,"serum")
