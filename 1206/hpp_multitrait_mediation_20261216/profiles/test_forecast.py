from unittest import TestCase
import forecast as f
import numpy as np
import pandas as pd
from test_sweep import cohort


def sample():
    n=820
    r=np.random.default_rng(582)
    d,_=cohort(n,482)
    d.loc[400:599,"role"]="reserved"
    d.loc[600:,"role"]="outside"
    for k in ["meanCGM","daySD","dayCV","pre","pre_nearest"]:
        d[k]=r.normal(size=n)
    d["post"]=d.pre+.12*r.normal(size=n)
    d["post_nearest"]=d.pre_nearest+.2*r.normal(size=n)
    for key,offset in [("pre_day",-1),("last",8),("base_bmi_date",3),("endCGM",6),
                       ("gut_date",9),("post_day",99)]:
        d[key]=d["first"]+pd.Timedelta(days=offset)
    return d


class Forecast(TestCase):
    def test_boundary(self):
        d=sample()
        d.loc[0,"post_day"]-=pd.Timedelta(days=1)
        d.loc[1,"endCGM"]=d.loc[1,"gut_date"]
        d.loc[2,"pre_day"]=d.loc[2,"first"]
        d.loc[3,"base_bmi_date"]=d.loc[3,"post_day"]
        t=f.temporally_ordered(d)
        self.assertEqual(t.index.min(),4)
        d.loc[21,"role"]="reserved"
        with self.assertRaisesRegex(ValueError,"family overlap"):
            f.temporally_ordered(d)

    def test_outcome_isolation(self):
        d=f.temporally_ordered(sample())
        y,p=f.frozen(d,"average")
        d.loc[d.role.ne("discovery"),"post"]+=50
        w,v=f.frozen(d,"average")
        np.testing.assert_allclose(w-y,50.)
        np.testing.assert_allclose(p,v)
        d.loc[805,"gut_upf"]+=1.e4
        _,v=f.frozen(d,"average")
        np.testing.assert_allclose(v[:-15],p[:-15])

    def test_gain(self):
        t=f.temporally_ordered(sample())
        result=f.paired(t,draws=399)
        self.assertEqual(result["n"],420)
        self.assertEqual(result["families"],210)
        self.assertGreater(result["critical"],1.96)
        for v in result["results"].values():
            self.assertGreater(v["gains"]["prior_vs_diet"]["simultaneous"][0],60.)
            self.assertAlmostEqual(v["r2"]["all"]-v["r2"]["prior"],
                                   v["gains"]["all_vs_prior_cgm"]["value"]+
                                   v["gains"]["prior_cgm_vs_prior"]["value"])

    def test_draws(self):
        z=np.repeat(f.s.EVAL,[9,4])
        w=f.weights(z,np.random.default_rng(491),34)
        np.testing.assert_array_equal(w[:,:9].sum(1),9)
        np.testing.assert_array_equal(w[:,9:].sum(1),4)
