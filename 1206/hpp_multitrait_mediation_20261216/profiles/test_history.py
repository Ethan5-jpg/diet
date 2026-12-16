from unittest import TestCase
import numpy as np
import pandas as pd
import history as h
from test_sweep import cohort


class History(TestCase):
    def test_exclusion(self):
        d=pd.DataFrame({"first":pd.Timestamp("2020-10-10"),"last":pd.Timestamp("2020-10-16"),
                        "gut_date":pd.Timestamp("2020-11-01"),h.FAM:[1,1,2,3],"late_tg":np.nan})
        assay=pd.Series([pd.Timestamp("2020-10-09")]*4)
        assay.loc[3]=pd.NaT
        t=pd.DataFrame({h.PID:[0,0,1,2,2,3],
                        "date":pd.to_datetime(["2020-10-01","2021-05-01","2020-07-01",
                                               "2020-10-09","2020-05-01","2020-03-01"]),
                        "tg":[1.,2.,3.,5.,8.,4.]})
        z=h.history(d,t,assay)
        self.assertEqual(z.index.tolist(),[0,1,2])
        self.assertEqual(z.independent.tolist(),[False,False,True])
        self.assertEqual(z.loc[2,"pre"],np.log(8))
        self.assertEqual(z.loc[2,"pre_count"],1)

    def test_factorial(self):
        n=444
        gen=np.random.default_rng(1229)
        d,_=cohort(n,115)
        d["role"]="reserved"
        d["pre"]=.45*d.upf_ordinary+gen.normal(size=n)
        d["pre_count"]=gen.integers(1,8,n)
        d["lag"]=gen.integers(1,730,n)
        y=d.pre.to_numpy()[:,None]+gen.normal(size=(n,2))
        result=h.analyze(d,y,gen.uniform(size=(n,2)),521)
        self.assertEqual(result["paths"],34)
        self.assertEqual(result["tests"],40)
        for m in result["estimates"].values():
            for r in m["targets"].values():
                v={k:w["value"] for k,w in r["comparison"].items()}
                p={k:w["ab"] for k,w in r["curve"].items()}
                self.assertAlmostEqual(p["basic"]-p["past"],v["removed"])
                self.assertAlmostEqual(p["basic"]-p["all"],sum(v[k] for k in
                                       ("body_part","nutrition_part","history_part")))
                self.assertAlmostEqual(p["ext_past"],v["ext_past"])
