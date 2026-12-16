import unittest
import fiber_anchor as a
import numpy as np
import pandas as pd
from inventory import FAM


class Anchors(unittest.TestCase):
    def test_strict_dates(self):
        origin=pd.Timestamp("2020-01-02")
        d=pd.DataFrame({"first":origin,"gut_date":origin+pd.Timedelta(days=10)},index=range(4))
        v=origin+pd.to_timedelta([-731,-2,0,10],unit="D")
        self.assertEqual(a.before(d,pd.Series(v),"diary").tolist(),[False,True,False,False])
        self.assertEqual(a.before(d,pd.Series(v),"stool").tolist(),[False,True,True,False])

    def test_exclude_family_crossing_folds(self):
        t=pd.DataFrame({FAM:[1,1,2,3,4],"role":"discovery","cv_fold":range(5)})
        with self.assertRaises(ValueError):
            a.training_score(t,None)

    def test_common_training(self):
        rng=np.random.default_rng(8414)
        n=510
        from scores import SMOKE,ALCOHOL
        d=pd.DataFrame({FAM:np.arange(n),"role":"discovery","device":"g",
            "age_calendar_years":rng.normal(55,5,n),"sex_code":np.arange(n)%2,
            "first":pd.Timestamp("2023-06-01"),"kcal":2000,"days":6,
            SMOKE:"N",ALCOHOL:"N","fiber":rng.normal(size=n)})
        d[a.s.FOLD]=np.eye(5)[np.arange(n)%5]
        y=pd.DataFrame(rng.normal(size=(n,3)),columns=["lipid:x","lipid:y","meanCGM"])
        y.loc[:39,"meanCGM"]=np.nan
        y.loc[45:74,["lipid:x","lipid:y"]]=np.nan
        scores=a.profiles(d,y,rng.normal(size=n))
        self.assertEqual([k[-1] for k in scores.values()],[n-70]*2)
        d.loc[8,"role"]="outside"
        with self.assertRaises(ValueError):
            a.profiles(d,y,rng.normal(size=n))
