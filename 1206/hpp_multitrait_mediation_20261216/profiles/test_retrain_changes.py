from unittest import TestCase
import numpy as np
import pandas as pd
import retrain_changes as r
from test_sweep import cohort


def example():
    d,_=cohort(940,826)
    rng=np.random.default_rng(443)
    d["days"]=8
    d.loc[600:,"role"]="reserved"
    d["holdout"]=0.
    d["upf_high"]=d.upf+rng.uniform(size=len(d))
    for k in ["fiber","upf"]:
        d["r_"+k]=d[k]+rng.normal(size=len(d))
    d["r_upf_high"]=d.r_upf+rng.uniform(size=len(d))
    for k in [*r.split.SHIFT,"d_carb","d_protein","d_sodium"]:
        d[k]=rng.normal(size=len(d))
    d["r_gap"]+=500
    for i,k in enumerate(["last","gut_date","r_first","r_last","r_gut_date"]):
        d[k]=d["first"]+pd.Timedelta(days=130*(i+1))
    ab=rng.lognormal(size=(len(d)+340,16))
    ab/=ab.sum(1,keepdims=True)
    return d.iloc[:600].copy(),d.iloc[600:].copy(),ab[:600],ab[600:940],ab[940:]


class Changes(TestCase):
    def test_frozen_first_wave(self):
        tr,d,base,a,b=example()
        bundle=r.bundle(tr,d,base,a,b)
        point,details,n=r.sample(bundle,0)
        cal=r.split.calibration(tr[["upf","fiber"]].to_numpy())
        spec=r.split.train(tr,base,tr[["upf","fiber"]].to_numpy(),cal)
        diff=r.split.apply_score(b,spec)-r.split.apply_score(a,spec)
        ref=r.split.change(d,cal,diff)
        for k,u in ref["results"].items():
            self.assertAlmostEqual(point["lower/"+k],u["slope"])
            self.assertAlmostEqual(details["lower/"+k]["p"],u["p"])
        self.assertEqual(r.sample(bundle,22),r.sample(bundle,22))
        self.assertNotEqual(r.sample(bundle,21),r.sample(bundle,22))
        z=np.stack([list(r.sample(bundle,k)[0].values()) for k in range(1,51)])
        u=r.summarize(point,details,z)
        self.assertEqual(len(u["contrast"]),4)
        self.assertTrue(all(v["holm"]>=v["p"] for v in u["results"].values()))

    def test_visit_2_cannot_enter_training(self):
        tr,d,base,a,b=example()
        c=r.bundle(tr,d,base,a,b)
        x,f,l=c[3:6]
        ids=np.arange(len(tr))
        z,_=r.calibrate(x,f,l,ids)
        diff,_=r.calibrate(x,f,l*2,ids)
        np.testing.assert_array_equal(z,diff)
        d.loc[d.index[0],"r_upf_high"]=-100.
        with self.assertRaisesRegex(ValueError,"bounds"):
            r.bundle(tr,d,base,a,b)
        d.loc[d.index[0],r.FAM]=tr[r.FAM].iloc[0]
        with self.assertRaisesRegex(ValueError,"family split"):
            r.bundle(tr,d,base,a,b)
