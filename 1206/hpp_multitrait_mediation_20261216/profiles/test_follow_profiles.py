from unittest import TestCase
import numpy as np
import pandas as pd
import follow_profiles as p
from test_sweep import cohort
from paths import path


class Progression(TestCase):
    def test_laboratory_windows(self):
        day=pd.Timestamp("2020-01-01")
        d=pd.DataFrame({"first":[day],"gut_date":[day+pd.Timedelta(days=3)]},index=[27])
        t=pd.DataFrame({p.PID:[27]*8,"cohort":["10k"]*8,
            "collection_date":day+pd.to_timedelta([-366,-3,-1,-1,1,92,93,99],unit="D"),
            "a":[1,3,2,8,1,4,6,7],"b":[5,8,np.nan,-1,8,9,np.nan,1]})
        past,later,_,_=p.lab_windows(d,t,["a","b"])
        np.testing.assert_allclose(past.iloc[0],[np.nan,8.])
        np.testing.assert_allclose(later.iloc[0],[6.,1.])

    def test_calendar_boundaries(self):
        m=pd.Timestamp("2020-06-01")
        d=pd.DataFrame({"first":[m-pd.Timedelta(days=10)]*5,
                        "last":[m-pd.Timedelta(days=2)]*5,"gut_date":[m]*5})
        past=m+pd.Series(pd.to_timedelta([-10,-11,-5,-50,0],unit="D"))
        post=m+pd.Series(pd.to_timedelta([90,1095,89,1096,300],unit="D"))
        self.assertEqual(p.eligible(d,"pre_stool",past,post).tolist(),[True,True,False,False,False])
        self.assertEqual(p.eligible(d,"pre_diary",past,post).tolist(),[False,True,False,False,False])

    def test_observed_pair(self):
        a=pd.DataFrame({"z":[1.,2.],"u":[np.nan,3.]})
        b=pd.DataFrame({"z":[2.,np.nan],"u":[6.,1.]})
        w=(["z","u"],np.array([[0,0],[5,5],[0,0],[1,1]]),np.array([1.,2.]),100)
        z,f=p.project((a,b),w)
        np.testing.assert_allclose(f,[.5,.5])
        np.testing.assert_allclose(z,[[1.,2.],[6.,2.]])
        with self.assertRaisesRegex(ValueError,"ordering"):
            p.project((a,b.iloc[::-1]),w)

    def test_pairing_and_multiple_testing(self):
        train,y=cohort(590,81)
        w0=p.s.learn(train,y)
        d,raw=cohort(620,82)
        d["role"]=np.where(np.arange(len(d))<360,"reserved","outside")
        d["gut_date"]=d["first"]+pd.Timedelta(days=15)
        d["last"]=d.gut_date-pd.Timedelta(days=4)
        d["holdout"]=d.role.eq("outside").astype(float)
        w={(k,x):w0["body",x] for k in p.GROUPS for x in p.s.X_NAMES}
        y1=raw+np.random.default_rng(37).normal(size=raw.shape)
        t0=d["first"]-pd.Timedelta(days=1)
        t1=d.gut_date+pd.Timedelta(days=450)
        obs={k:(raw,y1,t0,t1) for k in p.GROUPS}
        z=p.run(d,w,obs,reps=199)
        self.assertEqual(z["tests"],108)
        self.assertEqual(z["estimated"],108)
        v=z["results"]["body/pre_diary/upf"]
        self.assertEqual(v["roles"],[360,260])
        r=v["estimates"]["forward"]
        values,f=p.project((raw,y1),w["body","upf"])
        ref=path(d.assign(before=values[:,0],after=values[:,1]),"upf","upf_ordinary","after",
                 extra=["before"],c_more=d[["holdout"]].to_numpy())
        self.assertAlmostEqual(r["ab"],ref["ab"])
        self.assertAlmostEqual(r["p"],ref["joint"])
        self.assertGreaterEqual(r["holm"],r["p"])
        self.assertIsNone(p.model(d.iloc[:80],values[:80],f[:80],"fiber"))
