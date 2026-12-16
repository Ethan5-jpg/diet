from unittest import TestCase
import numpy as np
import pandas as pd
import paired_history as u
from test_contrast_boot import synthetic
from test_contrast_time import dates


class EarlierTests(TestCase):
    def test_window_precedes_every_measurement(self):
        d=dates(synthetic()[1].iloc[:5]).reset_index(drop=True)
        day=d["first"]-pd.to_timedelta([10,8,0,5,10],unit="D")
        d.loc[1,"startCGM"]=day.iloc[1]-pd.Timedelta(3,"D")
        day.loc[3]=pd.NaT
        w=pd.DataFrame({u.PID:[0,0,0,0,1,2,3,4],"tg":[1.,4.,8.,16.,2.,3.,4.,2.],"glu":2.})
        w["date"]=w[u.PID].map(d["first"])-pd.to_timedelta([11,740,10,741,10,1,10,12],unit="D")
        w.loc[7,"glu"]=0.
        h=u.history(d,day,w)
        self.assertEqual(list(h.dropna().index),[0,2])
        self.assertEqual(h.loc[0,"visits"],2)
        self.assertAlmostEqual(h.loc[0,"tg"],np.log(2))
        self.assertEqual(h.loc[0,"lag"],1.)
        with self.assertRaisesRegex(ValueError,"nonunique"):
            u.history(d,day,pd.concat([w,w]))

    def test_matched_change(self):
        tr,d,ab,raw=synthetic()
        d=dates(d)
        inputs=u.ct.projections(u.cb.bundle(tr,d,ab,raw),d)
        rng=np.random.default_rng(62)
        h=pd.DataFrame({"tg":rng.normal(size=len(d)),"glu":rng.normal(size=len(d)),
                        "visits":2,"lag":60},index=d.index)
        h.iloc[0,0]=np.nan
        by={k:u.analyze(d,inputs,h,k,13,reps=999) for k in u.s.EVAL}
        self.assertEqual(sum(v["n"] for v in by.values()),len(d)-1)
        for label,z in by.items():
            w=z["comparisons"]
            self.assertEqual(len(w),40)
            self.assertAlmostEqual(w["upf/basic/lipid"]["value"]-w["upf/prior/lipid"]["value"],
                                   w["upf/basic/change_lipid"]["value"])
        q=u.replicate(by)
        self.assertEqual(len(q),20)
        self.assertTrue(all(r["holm"]>=r["p"] for r in q.values()))
        with self.assertRaisesRegex(ValueError,"alignment"):
            u.analyze(d,inputs,h.iloc[::-1],u.s.EVAL[0],13,reps=99)

    def test_mixed_signs(self):
        dummy={k:dict(paths={str(j):dict(a=.3,b=.2,p=.00001) for j in range(20)}) for k in u.s.EVAL}
        dummy["reserved"]["paths"]["0"]["b"]=-.2
        result=u.replicate(dummy)
        self.assertEqual(result["0"]["holm"],1.)
        self.assertLess(result["1"]["holm"],.05)
