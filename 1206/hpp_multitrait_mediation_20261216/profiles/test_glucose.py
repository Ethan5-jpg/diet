from unittest import TestCase
import glucose as g
import numpy as np
import pandas as pd
from test_cgm_field import sample


class Glucose(TestCase):
    def test_replication(self):
        r={"u":dict(a=.4,b=-.05,ab=-.02,p=.003)}
        o={"u":dict(a=.5,b=-.02,ab=-.01,p=.004)}
        self.assertAlmostEqual(g.replication(r,o,10)["u"]["holm"],.04)
        o["u"]["b"]=.02
        self.assertEqual(g.replication(r,o,10)["u"]["p"],1.)

    def test_overlap(self):
        d,y=sample(500,3)
        d["meanCGM"]=y.meanCGM
        d.loc[:299,"fatmass"]=np.nan
        self.assertEqual(g.support(d).sum(),300)
        d.loc[12,"fatmass"]=1.
        self.assertFalse(g.support(d).iloc[13])

    def test_challenges(self):
        tr,y=sample(640,94)
        specs=g.s.learn(tr,y,["cgm"])
        selected={x:g.field.nominate(tr,y,x)["target"] for x in g.X}
        d,t=sample(720,93)
        d["role"]="reserved"
        d.loc[0:301,"fatmass"]=np.nan
        d.loc[400:,"device"]="two"
        d["meanCGM"]=t.meanCGM
        d["last"]=d["first"]+pd.Timedelta(days=5)
        d["gut_date"]=d["last"]+pd.Timedelta(days=9)
        d["startCGM"]=d["first"]
        d["endCGM"]=d["last"]
        res=g.evaluate(d,t,specs,selected,["one","two"],743,399)
        self.assertEqual(res["n"],720)
        self.assertEqual(res["new"],302)
        self.assertEqual(res["ordered"],0)
        self.assertEqual(len(res["detail"]),32)
        self.assertEqual(len(res["allset"]),10)
        for key,v in res["detail"].items():
            if key.endswith("/given_mean"):
                self.assertNotIn("gap",v)
            else:
                self.assertLessEqual(v["vs_mean"][0],v["gap"])
                self.assertGreaterEqual(v["vs_mean"][1],v["gap"])
